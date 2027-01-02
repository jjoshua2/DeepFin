# Operations

Detailed procedures; [CLAUDE.md](../CLAUDE.md) carries durable constraints. Read the
section relevant to the task. Dated measurements and incident descriptions retain
their original context; verify paths, process ownership and loaded code before acting.

## Preparing a live change

Identify the owning checkout, process and loaded revision, YAML, tune directory,
observers and resource budget before touching a run. Editing or merging code does not
replace code already loaded in a process. Build and test in an isolated checkout;
plan adoption and any necessary restart against the actual running revision.

For YAML changes, trace `utils/config_yaml.py`, `tune/trial_config.py`, the reload
path in `tune/trainable_config_ops.py`, and the actual consumer. An unknown key can
reject a whole mid-run reload while leaving the old config active; at launch there is
no old config to fall back to. A schema-known value can still fail validation and kill
a trial, reach an unchecked consumer, or be skipped by live reload. A few keys are
declined rather than fatal mid-run: the old value is kept, the other edits in the save
still apply, and the same value refuses to start at launch. This covers the SF
budget/topology combination and `selfplay.mcts`. A retired key
(`config_keys.RETIRED_CONFIG_KEYS`) is neither: the loader and the trial drop it with
a warning at launch, on live reload and on resume, and it can simply be deleted. For
`selfplay.mcts`, anything but `gumbel` in any case is declined. That includes `puct`,
retired for selfplay/arena on 2026-11-14, blank, and `off`, which YAML reads as
`false`. The trial log then shows `[trial] ERROR YAML reload: mcts=... NOT applied`.
Removing a key may not remove its previous overlay. Validate a copy with
`flatten_run_config_defaults` and `TrialConfig.from_dict`, then check the consumer and
verify the realized setting after adoption. Parsing alone proves none of those effects.
Before restart, compare the live keys with the target revision's schema, not just with
that revision's sample YAML.

⚑ **Tablebase labels change on restart (#1631).** Code from #1631 on defaults
`syzygy_outcome_mode` to `rule50_v1`: cursed wins / blessed losses become draws, and
tablebase wins count only at a reset halfmove clock. That applies to adjudication,
label rescoring and the in-search probe. A run whose yaml does not set the key
switches labels at the restart onto that code, which is a data-affecting change that
needs its record. To keep the old labels, put `syzygy_outcome_mode: theoretical_wdl`
in the yaml the restart reads **before** the restart. ⚑ The key is valid on main
before and after #1631, **but not on the live checkout's code (`a38988814`)**, which
refuses it as an unknown `selfplay:` key (category (a): fatal at launch, and a
mid-run reload is rejected). Put the pin only in the deploy copy of the yaml; never
in `<live>/configs/pbt2_small.yaml` while live code runs it (see
`docs/deploy_readiness_2026-12-03.md` §1). Shards record the rule in
`ShardMeta.syzygy_outcome_mode`.

Switching to `rule50_v1` likewise means writing `syzygy_outcome_mode: rule50_v1`
explicitly and restarting. Deleting a `theoretical_wdl` pin does not switch a resumed
trial, and a mid-run edit is skipped. Adoption is `ShardMeta.syzygy_outcome_mode ==
"rule50_v1"` on new shards.

Switching a live run to `rule50_v1` needs an experiment record on main before the
restart (CLAUDE.md "Experiments" rule 1), one data-affecting change per readout window.
Its required fields, to be filled in (this is a stub, not a launch):

- **Hypothesis:** labelling cursed wins / blessed losses as draws and wins only at a
  reset clock (the TCEC rules the engine plays under) does not cost strength, and
  stops the value head learning results the 50-move rule does not award.
- **Control:** the same run's net at the restart iteration, with labels under
  `theoretical_wdl` (or the pre-switch window), pinned by path and step.
- **Yardstick (one, exact command):** to be chosen per `docs/eval_protocol.md`, e.g. a
  banked `scripts/arena_standard.py` final of the post-switch net against the control.
- **Threshold:** the pre-committed kill and success rule on that yardstick.
- **Recovery:** write `syzygy_outcome_mode: theoretical_wdl` explicitly and **restart**
  (restart-required: the key is in `_LIVE_RELOAD_SKIPPED_KEYS`, so a mid-run edit is
  skipped; deleting the line reverts nothing, because Ray's saved trial config keeps the old
  value). Verify on the first new shard's `ShardMeta.syzygy_outcome_mode`. Take a salvage
  export before the switch; the replay window keeps
  `rule50_v1` rows until they age out (`ShardMeta.syzygy_outcome_mode` identifies them).
- **Confounds:** expected effect is small (23 of 35,223 sampled TB positions are
  cursed/blessed), plus games that play on from positive-clock wins and search leaves
  that lose their TB value at positive clocks.

The 2026-12-01 audit of deploying main over the live `ops/live-20260725` run (config,
checkpoint/replay state, extensions, behaviour changes, plan and rollback) is
[deploy_readiness_2026-12-01.md](deploy_readiness_2026-12-01.md).

Before a change whose effects survive a config revert, export current recovery state:

```bash
./scripts/train.sh salvage-export --top-n 1 --metric training_iteration --out data/salvage/<label>
```

Use `training_iteration` to select recent state; the default ranking metric can select
an older checkpoint. Inspect the export and record its donor, weights, optimizer/PID,
replay coverage and revision. Allow for its actual disk cost. Copy long-lived baselines
outside Ray's pruned directories. Consult the relevant procedure below before restore;
restoring a config alone leaves trained weights and changed replay in place.

For non-capturable NAdam, `Trainer` restores the optimizer's `step` and
`mu_product` tensors to CPU after loading state, matching fresh NAdam's placement.
Moments stay on the parameter device. A CUDA checkpoint load can otherwise place
these scalar tensors on CUDA, where eager NAdam repeatedly reads them through
`.item()`. The load hook covers both exact and ordinary resume, including delegated
optimizer loads; it leaves capturable groups and other optimizers unchanged.
Checkpoint values, scalar dtypes/shapes and parameter identities are preserved;
existing checkpoints do not need rewriting. Value fingerprints alone do not prove
device placement. The CUDA-conditional tests in `test_nadam_resume_host_scalars.py`
check placement and the next update against a same-device uninterrupted control;
they do not establish a measured speedup or CPU/CUDA bitwise equivalence. Adoption
still requires a separately selected runtime; a merge does not alter a live process.

## Pre-deploy check

`scripts/predeploy_check.py` gathers the checks above into one read-only run. Use it
from the deploy checkout, with the interpreter `train.sh` uses, before restarting a
live run onto main:

```bash
cd ~/projects/chess-worktrees/deploy-main
python3 scripts/predeploy_check.py --config <the yaml the restart will read> \
    --checkpoint-dir <trial>/checkpoint_NNNNNN [--trainer-pt <file>] [--holdout-npz <file>] \
    [--replay-dir <trial replay dir>] [--live-dir <live checkout>] [--bank-dir <BANK_DIR>]
```

Point `--checkpoint-dir` at the trial's newest checkpoint, because Ray resumes from the
newest one. The run keeps writing checkpoints until it is stopped, so if a new one appears
after this check, re-run the checkpoint checks against it after stopping the run and
before the restart.

It stops, restarts and edits nothing. It reads the yaml through a temporary copy, and
it runs the strict resume on a temporary folder of copied sidecars and symlinked weights.
Its child processes hide the GPU and run at `nice -n 19` on one thread. Every git
command it runs passes `--no-optional-locks`. With `--live-dir` it reads the live
HEAD and imports live code in a child process whose working directory and run
`--work-dir` are temporary; it builds, checks out and writes nothing there. It exits 1
if any line reads FAIL, and 2 for bad arguments, including a missing path or a file
where a folder belongs. A failing probe's line carries the tail of its output.

| Check | What it proves | Source |
| --- | --- | --- |
| `checkout` | The deploy checkout is not the live one or an `ops/live-*` branch (FAIL). It WARNs when HEAD is not the local `origin/main` or tracked files are modified. | branch lifecycle |
| `live-revision`, `live-only-commits` (`--live-dir`) | The PRs and production files the deploy adds. A WARN lists commits on live that this checkout lacks, which the deploy would drop. | branch lifecycle |
| `import-path` | Under `train.sh`'s `PYTHONPATH=.` launch, `chess_anti_engine` imports from this checkout. It does not look for an editable install that points at live. | deploy readiness 12-03 |
| `extensions` | The `train.sh` extension gate passes here: built in this checkout, current, with build records. | `train.sh` |
| `config-launch`, `config-trial` | `run.main()` accepts the yaml as `train.sh`'s restart runs it (`--mode tune --resume`) up to `run_tune`, which is replaced by a capture that raises, so nothing starts, and `TrialConfig.from_dict` accepts it. These are failure classes (a) and (b); a retired key (class (d)) is dropped with a warning and does not fail. A C-core gate exit is reported as an extension problem, not a config refusal. They judge the config the yaml realizes. On `--resume` the trial runs on its saved `experiment_state` config patched with the yaml, and `run_tune`'s own checks, its resume checks included, are not run here; `strict-resume` covers the checkpoint. A retired key saved in `experiment_state` is dropped with a warning when the resumed trial starts. Ray is blocked from importing during the launch. | CLAUDE.md |
| `config-diff` (`--live-dir`) | The same launch runs on live code. It diffs three layers: the captured base config, the `TrialConfig` fields and `trainer_kwargs_from_config`. Defaults of keys the yaml never sets are included. Changed values and keys only one side realizes are WARN; run-specific keys (`work_dir`, `_yaml_config_path`, `device`) are left out. These are what the YAML realizes on each side, not what the resumed trial runs with: on `--resume` the trial keeps its saved `experiment_state` value for any key the YAML does not set (topology and `RESUME_FOLLOW_LAUNCH_KEYS` keys excepted), so a changed `run.py` default for such a key does not reach it, while keys the saved config lacks, and the `TrialConfig` and `Trainer` defaults for them, do. If live code cannot realize the yaml, the line WARNs with the cause; when that cause is a config refusal, a rollback onto live code needs the yaml it ran with. | deploy readiness 12-03 |
| `aot-packages` | The packages of each AOT route the config turns on carry #1949's shape metadata: `distributed_inference_aot_dir` (the broker; skipped when `distributed_inference_broker_enabled` is off, because only the broker reads it) and `distributed_worker_aot_dir` (the workers; skipped when `distributed_worker_threaded` is on, which ignores it, and when the broker is on, because workers with broker slots build no local evaluator). Only `chess_b*.pt2` files count, the names `load_aot_packages` loads. A folder with none is a FAIL, because that route refuses to start, and so is a package that cannot be read or decompressed. Skipped when AOT is off, as in production, and when the launch check did not complete. | #1949 |
| `shm-attach` | On this interpreter, a broker-slot client attach reads the slot without calling the resource tracker, and its close leaves the broker's segment in place. Python before 3.13 takes the POSIX path. | #1949 |
| `checkpoint-files`, `holdout`, `pid-state` | The resume's required files: `trainer.pt`, `trial_meta.json` with its required keys, `rng_state.json`, and `replay_identity.json` when a replay fingerprint is recorded. With `--trainer-pt` or `--holdout-npz` the checkpoint folder must hold the same file (the same file, or the same size and SHA-256), because the restart reads it there; a missing or different file is a FAIL. The holdout verifies against the recorded row count and the checkpoint's own encoding, and against its SHA-256 when one is recorded (only checkpoints written since #1950 record it). A checkpoint that records no row count must at least load, because its resume would silently start an empty holdout instead of refusing. Rows that verify but were written with another input encoding than the run's (a deliberate encoding migration) are a WARN: the refill (`load_holdout_rows`) discards them. A recorded SHA-256 without a recorded row count is a FAIL, because the resume refuses it, and so is a `holdout_generation` that `int()` rejects, because the resume crashes on it. Every PASS or WARN holdout line ends with the `restored_rows`, `frozen` and `generation` the restart's `holdout init` line should show; `restored_rows` is at most the run's `holdout_capacity`, because the refill keeps only the newest rows that fit, and any resume that restores no rows advances the generation by one. The PID check runs the same `_init_pid(..., require_complete=True)` as a restart, using the launch config. A live resume may retain bounds from `experiment_state` when omitted from that config. A refusal is a FAIL. An accepted restore that changes `nodes`, `wdl_regret` or the saved fractional `nodes_lever_value` is a WARN. Check the displayed changes against the intended launch bounds before comparing performance across the restart. | #1950, #1955, #1627 |
| `strict-resume` | `scripts/strict_resume.py` restores the checkpoint on CPU, and with `--replay-dir` checks the replay record. Any WARNING line makes it WARN, except the CPU-resume note that the recorded CUDA generator states were skipped, which a GPU run's checkpoint always prints here; it stays in the details. `--skip-strict-resume` leaves it out; it needs about twice `trainer.pt` in memory. | #1653 |
| `checkpoint-bank` (`--bank-dir`) | The rolling checkpoint bank's newest copy is recent (`loop_health`'s rule, default 400 min), so a rollback copy exists. | `loop_health` |
| `processes` | Information only: which training, worker, watchdog and ratchet processes run, and from which directory (`cwd=?` where it cannot be read). | |

It then prints what can only be watched after the restart: selfplay throughput, the
restart order of the two loops, the `holdout init` line and the mapped `.so` files.
Throughput is read from the workers' once-a-minute lines: `broker client stats`
(`pos_s`, `complete_pos_s`, `wait_ms`, `roundtrip_ms`) with the inference broker on, and
`dispatcher live stats` (`leaf_per_s`, `complete_pos_s`, `avg_wait_ms`) with it off, which
only threaded self-play logs. Items tied to one PR are printed only when the deploy adds
that PR, judged from merge commits against the live HEAD. When the live HEAD is unknown
(no `--live-dir`, or a live commit this checkout lacks) they are all printed, labelled "if
this deploy includes #NNNN". These items cover the #1949 polling back-off, the #1951 replay
report column, and the UCI-only prewarm change (#1954). They also give Confounds notes for
#1947, where positions with only kings and bishops, all on squares of one colour, are now
dead draws for any number of bishops (after underpromotions), and for #1948.

## Driving training

Gradient clipping defaults to `train.grad_clip_mode: zclip`: adaptive ZClip plus
the configured fixed norm cap. Setting `zclip_max_norm: null` removes only that
fixed cap. To disable both forms of clipping for an explicitly planned experiment,
set `grad_clip_mode: none` and `zclip_max_norm: null` together. The trainer still
measures gradient norms and rejects nonfinite optimizer steps; it leaves gradients
and ZClip's adaptive state unchanged. The mode requires a restart, and exact
checkpoint continuation refuses a different mode (older checkpoints mean `zclip`).
A live cap edit is refused while clipping is disabled. These controls do not
change the optimizer's parameter groups or weight decay.

Gradient-norm columns are statistics of pre-clip per-step norms over one
`train_steps` call: `grad_norm_median` / `_p95` / `_max` are order statistics,
`grad_norm_samples` is the step count (non-finite steps included), and every
other `grad_norm_*` column is a mean. They appear in `progress.csv`
and in a simple-loop phase's `metrics.json` `trainer_metrics`. When a phase is
snapshotted into more than one chunk, that top-level object holds only the
merged losses plus `chunks`, and every gradient column (old and new) exists only
per chunk, under `trainer_metrics.chunks[i]`. Only `grad_norm_total` is
comparable across optimizers: it covers every trainable gradient for every
optimizer. Under Muon or Aurora the clip acts on the AdamW group alone, so
`grad_norm_mean` / `_median` / `_p95` / `_max` and `grad_norm_adamw` exclude
the matrix tensors. Under NAdamW, AdamW or SOAP they cover the whole model, and
`grad_norm_mean` and `grad_norm_adamw` then equal `grad_norm_total`; the median,
p95 and max are different statistics of the same series. `grad_norm_matrix` is the
Muon or Aurora matrix group (0 otherwise); `grad_norm_aurora` is a deprecated
alias with the same value under either optimizer, kept for banked records. The
per-step identity `total² = adamw² + matrix²` does not carry over to the
iteration means. Records written before `grad_norm_total` existed hold only the
group columns, and their `grad_norm_mean` is comparable only within one
optimizer family.

`scripts/train.sh` manages the PID file, log, and Ray cleanup.

The train/tune driver raises an error when Ray returns any trial in `ERROR` state,
even if `Tuner.fit()` itself returned normally. The CLI then exits nonzero after
sidecar cleanup. SIGTERM stops (`train.sh stop`, a graceful restart) end the driver
before this check, so they never raise this error; Ray's driver SIGTERM handler
still exits with status 15, which records the stop, not a trial failure. A SIGTERM
that lands before `ray.init` (during server/broker launch) gets the default action
instead (status 143, no Python cleanup), and `train.sh stop` sends SIGKILL if the
driver has not exited 15 s after its SIGTERM. Non-error scheduler stops and
graceful unfinished results retain their normal return behavior; an exit code
alone does not establish a completed iteration, valid checkpoint, or qualified
experiment readout.

```bash
./scripts/train.sh start                   # auto-resumes if $WORK_DIR/tune state exists; else fresh
./scripts/train.sh start --fresh           # force a fresh run (ignore prior tune state)
./scripts/train.sh stop                    # SIGTERM + this run's Ray (driver session) + orphan worker sweep
./scripts/train.sh restart                 # stop + start (auto-resume same as start)
./scripts/train.sh status | log            # status / tail -f log
```

`start` auto-passes `--resume` when `$WORK_DIR/tune/experiment_state-*.json` exists.
Without that, restarting after a stop silently drops the running trial and spawns a
random-init one. A `--resume` that finds no usable experiment state under the
run's `work_dir` (`--work-dir`, else the yaml key) **refuses** (`NothingToResumeError`) instead of starting a fresh
trial. It refuses before anything is created or launched, so the target dir is left as it
was. `train.sh start --resume` also checks this synchronously and exits 1 (#1690); a
direct `run.py --resume` refusal is in its log. Before #1685 it started fresh, which with
`salvage_seed_pool_dir` set seeds a new trial from the pool.

`train.sh start` resolves `WORK_DIR` once, the way `run.py` does: a forwarded
`--work-dir` wins, else the `work_dir` of the yaml `run.py` loads (a forwarded `--config`
wins over `TRAIN_CONFIG`/the default, as `run.py` keeps the last `--config`; it is passed
once and `CHESS_ANTI_ENGINE_LIVE_CONFIG` follows it unless set by the operator), else
`runs`. Abbreviated `--work-dir`/`--config` spellings are refused. It **refuses** when
`TRAIN_WORK_DIR` is set and names another directory, so setting `TRAIN_WORK_DIR` alone no
longer selects a run dir: point the yaml (or `--work-dir`) at it. The resolved value drives
the state probe, the resume decision and the observers (#1690). Before, the auto-resume
test looked under `TRAIN_WORK_DIR` while the run started in the yaml's `work_dir`.

A **fresh** start (no `--resume`) **refuses** (`FreshStartOverExistingRunError`) when the
target `<work_dir>/tune` holds any `experiment_state-*.json`, before anything is created
or launched. A fresh start runs `_cleanup_old_tune_experiments` there, which deletes the
state files beyond `tune_keep_last_experiments` (counting the new one), then every trial
dir that only a pruned state file names (its checkpoints included) or that holds no
checkpoint, then policy logs whose trial dir is gone. The explicit opt-in is `run.py
--fresh-over-existing`, which `train.sh start --fresh` and `salvage-restart` pass. A
direct `run.py --mode tune` over the production yaml (e.g. `scripts/bench_batch_wait.sh`
on a copy of it) used to start fresh over, and prune, the production run; it now refuses.

`train.sh stop` stops only **this run's** Ray: every process left in the driver's
session (`train.sh` starts the driver with `setsid`, so the Ray head, `ray::` workers,
server and broker inherit its session id), except selfplay workers, which the orphan pass
drains with their SIGTERM grace. It no longer runs a bare `ray stop` or
`pkill -9 -f 'ray::'`/`'raylet'`, which killed every Ray job on the host (#1675 review).
`/tmp/chess_training.pid` is one path shared by every checkout, so `stop` first requires
the PID to be a `-m chess_anti_engine.run` driver whose cwd is this checkout, and refuses
otherwise (printing its cwd and argv): before, `train.sh stop` in one checkout stopped
another checkout's run. A driver that is not a session leader (not started by
`train.sh start`'s `setsid`) gets a warning, and `stop` exits 1 saying its Ray was not
stopped. The helpers live in `scripts/run_session_lib.sh`.

`scripts/recover_stall.sh` (the watchdog's unattended recovery) uses the same rules
instead of `pkill -9 -f` over `chess_anti_engine.run`, `raylet`, `gcs_server` and more,
host-wide. It kills only processes **individually** identified as this run's:
- this checkout's drivers (the pid file's, and any other alive with cwd = this checkout);
- the members of the session such a driver leads while it is alive (its Ray head and
  workers; a live PID is not reused, so every member descends from it);
- processes tagged `CAE_RUN_CHECKOUT=<this checkout>`: `train.sh start` puts the tag in the
  driver's environment only, every descendant inherits it, so a dead driver's Ray daemons
  and workers are found wherever they were re-parented;
- the run's server, broker and workers by parsed argv naming the run's server root
  (resolved from the yaml as the launch resolves it, including the `/mnt/c/chess_active/`
  mapping), when they are tagged with this checkout, or untagged with cwd = this checkout
  and not in a session led by another checkout's live driver.

**By design, anything that inherited the tag is the run's**: a process launched from
inside the driver's process tree (a shell or tool started by the trainer, an arena a trial
spawns) carries `CAE_RUN_CHECKOUT` and is killed with the run. Start such work from outside
the run's tree (another terminal) to keep it out of recovery.

Observed (2026-12-03, CPU-only Ray 2.53 smoke, `ray.init` from a `setsid` driver with the
tag): all 41 Ray processes (`gcs_server`, `raylet`, dashboard, dashboard agent, log monitor,
runtime-env agent, every `ray::` worker and an actor) sat in the driver's session and carried
the tag. Re-check at a live start: `ps -o pid,sid,cmd -s "$(cat /tmp/chess_training.pid)"`,
and for each of those PIDs `tr '\0' '\n' < /proc/<pid>/environ | grep -c '^CAE_RUN_CHECKOUT='`
(1 each).

The scans are fork-free bash over one snapshot of `/proc` (a `grep` prefilter for command
lines and for the tag), ~0.2 s, instead of ~0.8 s per scan.

A session is never swept by its id alone: a dead driver's or a dead terminal's session
holds whatever was started from it, and an untagged process there survives (the log lists
what was left). Runs started before the tag existed: a dead driver's untagged Ray daemons
are left (logged); restart them by hand if they hold the GPU.

**Refusals** (nothing killed, nothing restarted; lines in `scratchpad/recover_stall.log`,
also in `scratchpad/watchdog.log` when the watchdog ran it):

| exit | log line starts | meaning / action |
|---|---|---|
| 7 | `REFUSING (exit 7): intentional stop marker ... appeared or changed during recovery` (or the guard's marker refusal) | an operator stop/pause marker; the watchdog rolls its cooldown back and alerts `AUTO-RECOVER REFUSED ... marker` |
| 8 | `REFUSING (exit 8): pidfile pid=N is a chess_anti_engine.run driver of another checkout (cwd=...)` | the shared `/tmp/chess_training.pid` names another checkout's live run: stop it from its own checkout |
| 8 | `REFUSING (exit 8): processes on this run's server root R belong to another checkout: pid=N(tag=...)/(session leader S is a driver in ...)/(cwd=...)` | two checkouts share one server root (an absolute `distributed_server_root_override` in both yamls): give each its own root, or stop the other run |
| 9 | `FAILED (exit 9): train.sh start --config ... exited N after the teardown — training is DOWN` | the run was torn down but the restart refused or failed (its own message is just above in the log): fix it and start by hand |
| 2 | usage / guard library errors | fix the invocation |

On exit 8 the watchdog logs `recover_stall.sh REFUSED (rc=8): another checkout's run is in
the way`, alerts `AUTO-RECOVER REFUSED ... NEEDS HUMAN` once per incident, and keeps its
cooldown armed. Polls inside that cooldown share the refusal's alert key and word it as a
refusal (`AUTO-RECOVER REFUSED (last attempt rc=8 ...)`), not as "SUPPRESSED (re-stall within
cooldown of last recovery)". Each retry after the cooldown still writes its one
`AUTO-RECOVER FIRING` line (bounded by the cooldown); a repeat refusal does not alert again.
On exit 9 it logs `recover_stall.sh FAILED (rc=9)` and alerts `AUTO-RECOVER FAILED ... training
is DOWN` once. After a refusal (8 or 9) a retry is logged, not alerted, and an OK poll clears
the refusal and the cooldown stamp (no recovery happened to cool down from).

It re-checks the intentional-stop marker right before its `train.sh start`: a stop issued
during its GPU wait of up to ~5 min prevents the restart (exit 7). The restart repeats what
the run was launched with: `train.sh start` writes the config and a forwarded `--work-dir`
to this checkout's `scratchpad/train_launch.env` (gitignored on main; on the live branch
`scratchpad/` is not ignored, so the file shows as untracked there — do not commit it) (and
exports `TRAIN_CONFIG` to its observers), and recovery runs `train.sh start --config <it> [--work-dir <it>]`; with no
record, `--config` is `TRAIN_CONFIG` or the default. The server root is read from the same
yaml and work dir. Before, a run started with `--work-dir`/`--config` was torn down and the
bare restart refused on `TRAIN_WORK_DIR`, while recovery exited 0. Each victim is killed only
if its PID still has the start time it was identified with (a reused PID is skipped and
logged), and up to 3 rescans kill tagged processes forked after the first scan; any left are
logged.

`scripts/bench_batch_wait.sh` repoints every key its run writes to (`work_dir`, the
server and replay roots, the worker cache, the harvest file) into a scratch dir, passes
`--work-dir` there, and refuses (exit 3) if any other path-valued key outside a reviewed
read-only list points outside the scratch dir. It stops only its own driver's session
(it ran `ray stop --force`). `train.sh start` refuses an abbreviated `--work-dir`
(`--work`, `--work-d`, ...), which `run.py`'s argparse would accept.

On resume, the keys the driver writes for the server it just started
(`distributed_server_root`, `distributed_server_url`, `distributed_server_public_url`,
`distributed_worker_username`, `distributed_worker_password_file`), and the yaml path
`_yaml_config_path` that `run.py` records from `--config`
(`harness.RESUME_FOLLOW_LAUNCH_KEYS`), follow **this launch**, not Ray's saved trial
config. The trial re-reads that yaml at startup and every iteration and prints
`[trial] yaml: re-read every iteration from <path>`. Before this, a resumed trial kept
re-reading the yaml of the launch that created it, whatever `TRAIN_CONFIG` said. Each one that changes logs `[run_tune] WARNING: resume: <key> follows this
launch: <old> -> <new>`. Before #1685, a resume from a copied run dir kept the old server
root, so the trial ingested and published in the old tree while workers uploaded to the
new server. To abandon the current trial's state, pass `--fresh` or use
`salvage-restart` from a good pool; never `rm` the tune dir while a run is live.

**Fresh-start pruning (`tune_keep_last_experiments`).** A fresh start (`--fresh`,
`salvage-restart`; never `--resume`) prunes `$WORK_DIR/tune` before Ray starts. The
retention unit is an `experiment_state-*.json` file, not an experiment: every launch
and every resume writes one, so with `3` two resume state files of one experiment can
fill two slots. The count includes the state file the new launch is about to write, so
`2` keeps one prior state file. Only a state file that references a trial dir holding a
Ray checkpoint (`checkpoint_NNNNNN/trainer.pt`) uses a slot. State files from launches
that died before their first checkpoint (errored trial, empty `trial_data`, or a trial
never scheduled) use none, however many there are, and are kept while newer than the
oldest retained checkpointed one. What this does not cover: a launch that survives long
enough to write one checkpoint (about one iteration) does use a slot, so around salvage
restarts use `3` or more (the salvaged weights are also in the salvage pool). `0` or less
disables pruning; `1` refuses a fresh start over any existing artifacts — raise it or
use a new work dir (`--work-dir`, or the yaml's `work_dir`). `--resume` is not
a way out for a salvage restart: when the resumed trial has a Ray checkpoint it
restores that and ignores `--salvage-seed-pool-dir`. Pruning also removes trial dirs
that no retained state file references, with one exception: a trial dir holding a
checkpoint is deleted only when a readable state file being pruned names it (ordinary
rotation). If no readable `experiment_state-*.json` names it — its state files were
renamed (`.corrupt`, `.bak_*`), are unreadable, or Ray stopped writing
`relative_logdir` — it is kept and every fresh start prints
`WARNING: keeping unreferenced trial dir <path>`. That space is reclaimed by hand:
confirm the dir is not needed (or salvage-export it), then `rm -rf` it.

**`$CHESS_ANTI_ENGINE_LIVE_CONFIG` — which yaml the offline instruments treat as
production.** `train.sh` exports it (absolute path to `$TRAIN_CONFIG`, default
`configs/pbt2_small.yaml`), and ⚑ **that export reaches training and its observer
descendants ONLY.** `./scripts/train.sh start` runs the script in a SUBPROCESS, and a
subprocess cannot modify its parent, so the shell you launched training from still has
the variable unset. Read that as the normal case, not the exception: set it by hand in
**every** shell — including the one that started the run — that runs
`scripts/audit_targets.py`, `scripts/arena_standard.py --search-shape training`,
`scripts/value_regret.py` or `scripts/probe_policy_targets.py`:

```bash
export CHESS_ANTI_ENGINE_LIVE_CONFIG=/abs/path/to/live/tree/configs/pbt2_small.yaml
```

An isolated worktree's YAML may differ from the live file. Without an authoritative
reference, `audit_targets.py` refuses production training-target rows. Use
`--allow-stale-config` only for an intentionally non-production comparison; its dump
records `config_authority.authoritative = false`.

**Graceful pause before killing PBT**: `python3 scripts/graceful_restart.py` creates
`pause.txt` in the tune dir; active trials finish the current iteration, hold, then the
script restarts cleanly. Use it before a restart that would otherwise orphan a
mid-iteration trial.

**Observers** (auto-started by `train.sh start`, one instance each):
`scripts/watchdog_loop.sh` — stall detection with auto-recovery (confirmed stall →
`scripts/recover_stall.sh`; log `scratchpad/watchdog.log`); `scripts/monitor_fen.sh` —
cadenced FEN-panel reads + the seed retire/probation step (log
`scratchpad/live_read/monitor/`); `scripts/ratchet_loop.sh` — the daily strength
ratchet (log `scratchpad/ratchet_loop.log`).

### ⚑ Nothing restarts training over a deliberate stop

`train.sh stop` touches `/tmp/chess_training.intentional_stop` **before** it kills, and
every path that can (re)start training now consults it **for itself** — the check lives in
`scripts/intentional_stop_guard.sh`, which `recover_stall.sh` and `watchdog_pbt.sh`
source. It used to live only in the *callers*, which covered the watchdog route and left
the two routes a human drives directly wide open:

| route | before | now |
|---|---|---|
| `watchdog_loop.sh` → `recover_stall.sh` (confirmed stall) | caller tested the marker | caller **and** the script |
| `./scripts/recover_stall.sh` **by hand** | **no check anywhere** | refuses, exit 7 |
| `bash scripts/watchdog_pbt.sh` (tmux, launches `chess_anti_engine.run` directly) | **no check anywhere** | logs the refusal, does not restart, keeps polling |

⚑ One marker class this guard does **not** see, said plainly rather than implied: a pause
held *only* at the ephemeral Ray-session tune root
(`/tmp/ray/session_*/artifacts/.../driver_artifacts/`), which is named by the actor and not
reachable from a shell script. `train_watchdog.find_pause_txt` — the instrument that
produces the STALLED verdict in the first place — cannot see it either.

A refusal names **every** marker it saw and what that marker holds, so the operator knows
which file to remove. An intentional-stop marker **or** a pause marker refuses.

**⚑ The pause set is not one file.** The guard enumerates every marker the pause machinery
itself honours: the tune dir scanned **recursively** — root *and* per-trial
`train_trial_*/pause.txt`, the same set `train_watchdog.find_pause_txt` walks — plus a
`pause_file` configured in the live yaml, wherever it points. Checking only
`runs/pbt2_small/tune/pause.txt` let a per-trial pause through and recovery SIGKILLed a
deliberately parked run. A marker that is a **dangling symlink** or a directory also
refuses (`[ -e ]` alone follows the link and reads a dangling one as absent).

To override, pass `--ignore-intentional-stop` (alias `--force`). It is deliberate and
loud: one log line per marker being ignored, plus a line saying production is being
restarted against a deliberate stop. It is never the default, and an argument that is
neither of those two spellings is a usage error (exit 2) rather than a silently ignored
value — a typo'd override must not read as "the guard did not fire".

**The two scripts differ on purpose, and the difference is what each one can carry out:**

- `recover_stall.sh` **can** override a pause: it restarts through `train.sh start`, whose
  `clear_pause_markers` renames markers aside properly. An overridden run therefore clears
  the **whole** enumerated set, not just the root marker. The ordinary path clears nothing
  — it already proved no marker existed, so anything it found would belong to a window that
  is just opening.
- `watchdog_pbt.sh` **cannot**, so it refuses: `--ignore-intentional-stop` there overrides
  the **stop** marker only. It routes through neither `recover_stall.sh`'s teardown nor
  `train.sh start`, so a trial it launched over a pause would park at its own pause check
  within seconds while the log said `Restarted with PID N` — a silent wedge, worse than the
  refusal because the log asserts the opposite of what happened.
- On `watchdog_pbt.sh` the flag authorizes **one** restart and is consumed there. That loop
  runs for days in a tmux pane; a flag left set would turn one "bring it back up now" into
  standing permission to override every later stop.

**A refusal does not burn the recovery cooldown.** `watchdog_loop.sh` writes its
`RECOVER_STAMP` *before* invoking `recover_stall.sh` (deliberately — if the loop dies
mid-recovery the 2 h anti-flap bound must already be armed). On exit 7 it now rolls the
stamp back to exactly its previous value, logs `cooldown stamp rolled back`, and raises a
distinct `AUTO-RECOVER REFUSED` alert. Without the rollback a refusal suppressed recovery
for two hours for a recovery that never happened, and every genuine stall in that window
reported `SUPPRESSED (re-stall within cooldown of last recovery)` with no last recovery to
speak of.

⚑ `watchdog_pbt.sh` is guarded but still **bypasses `train.sh`**: its restart writes no
`/tmp/chess_training.pid`, runs no C-extension freshness check, starts no observers, and
exports neither `PYTORCH_NVML_BASED_CUDA_CHECK` nor `CHESS_ANTI_ENGINE_LIVE_CONFIG`. A run
it starts is one `train.sh status` / `train.sh stop` cannot see. Prefer
`./scripts/train.sh start`; `watchdog_loop.sh` covers the same ground properly.

**⚑ Ops scripts now operate on THE TREE THEY LIVE IN.** `monitor_fen.sh`,
`recover_stall.sh`, `run_bootstrap_512x16.sh` and **`bank_rolling_checkpoints.sh`** used
to `cd` to (or hardcode) an absolute root, so they drove the main checkout no matter where
they were launched from; they now derive it with `cd "$(dirname "$0")/.."`. Launched from
`train.sh` / `watchdog_loop.sh` in the repo root this is identical behaviour — but running
one **out of a `git worktree` now drives the worktree**, where `runs/` does not exist and
the script will find no trial. Given the standing "use a worktree for all branch work"
rule, run these from the main checkout, or `cd` there first. (`ratchet_common.sh` is
*sourced*, so it uses `${BASH_SOURCE[0]}`, not `$0`; `RATCHET_ROOT` / `WATCHDOG_ROOT`
still override.)

⚑⚑ **`bank_rolling_checkpoints.sh` is the one where that silently cost you something**, so
it now refuses instead: from a tree with no `runs/pbt2_small/tune` it prints `[bank] ERROR:
no tune dir at <path>` and exits **2**, where before it printed nothing, created an empty
`data/salvage/rolling`, and — with `ONCE` unset, i.e. in production — looped on that
forever. It is the rolling half of the **revert points** the experiment protocol depends
on, and Ray prunes the originals meanwhile, so a silently-empty bank is only discovered at
the moment a rollback is needed. `TUNE_DIR=<path>` overrides the location.

⚑ **Once running, it stops for good on any failed pass**, except a new checkpoint still
being written (exit 75, retried at the next poll). That includes its two deliberate stops:
bank dirs it cannot read or remove (a dead pass's stage dirs included) leave no KEEP slot to
publish into, or the newest copies stop verifying while entries over KEEP cannot be trimmed.
Each prints `[bank] ERROR: …` on its stderr and exits 1; nothing restarts it, and
`result.json` stays green (the frozen ledger's 2026-08-17 entry records it dead 16 days,
unnoticed). To notice, check that it is running
(`pgrep -f bank_rolling_checkpoints.sh`), or run `scripts/loop_health.py --bank-dir
<its BANK_DIR> --bank-max-age-min M`, which alerts once the newest copy there is older than M
minutes. Pass `--bank-dir` explicitly: its default, `data/salvage/rolling`, is resolved against
the directory you run the check from (from the daemon's checkout root, that is the daemon's own
default), and `--bank-dir` alone is refused. Set M to about twice the usual gap between two
copies (checkpoints whose index is a multiple of `EVERY`; the bank's own
entries show it), and at least that gap plus the daemon's `SLEEP` (900 s by default). The
alert also fires, as it should, for a new bank, after the daemon was down, and while training
is paused, until the next copy (up to a full copy gap after training resumes); and for a
daemon that retries every poll (`TEMPORARY SOURCE` in its log: an eligible checkpoint dir that
never got `trainer.pt` blocks every pass until it is pruned). To recover, read the ERROR, fix
the storage (or move the dirs it names out of `BANK_DIR`), and relaunch it with the same
`BANK_DIR`, `EVERY` and `KEEP`. Never delete bank entries to get it going.

Engine-running tools
(`blindspot_*`) do NOT have this problem — they discover the published Stockfish through
`chess_anti_engine.utils.engine_discovery`, which falls back from the current checkout to
the **main** checkout via `git rev-parse --git-common-dir`, because
`e2e_server/publish/` is untracked runtime output that exists only where it was
published. `CAE_STOCKFISH` overrides.

## The nightly pause window

`scripts/pause_window.sh <cmd>` runs a job with the trial parked and selfplay drained,
and `scripts/ratchet_loop.sh` wraps the whole daily ratchet in one. Measured 2026-08-09
(ledger: "the ack-gated pause window"): 1.89× the arena games in 0.46× the wall time,
and it costs the loop ~7 iterations against ~15 for the same ratchet run beside
training. Default ON; `CAE_RATCHET_PAUSE_WINDOW=0` opts out.

The **order is the mechanism**: snapshot each worker log's byte offset → touch
`pause.txt` → **wait for `.paused_<trial>.ack`** → SIGTERM the workers → run → clear the
marker. `_revive_fleet` runs inside the ingest phase, so it is inert only while the
trial is parked; draining before the ack just gets the fleet relaunched and the window
silently measures a contended machine.

### ⚑ Merging does not deploy it, and the ORDER of the two restarts matters

`train.sh:156-159` starts `ratchet_loop.sh` **once**, only if `pgrep` finds none, and
`stop()` never stops it (`watchdog_loop.sh` is started the same way, and likewise never
stopped). A long-running bash keeps the file it was launched with, so after a merge both
loops keep running the OLD scripts until they are replaced. `train.sh restart` does
**not** help: they are still running, so the `pgrep` guards skip them.

⚑ **THE HAZARD IS A MIXED GENERATION, NOT A CLOBBERED FILE.** Bash has already parsed
each `while true` loop as one compound command, so editing the files under the running
pids does not corrupt them — they simply keep the old behaviour forever. But everything
they *invoke* — `train_watchdog.py`, `recover_stall.sh`, `pause_window.sh`,
`daily_gate_ratchet.sh` — is re-exec'd fresh every poll and flips **immediately**. So the
moment the tree carries this change you have a **new `train_watchdog.py` returning exit 6
driven by an old `watchdog_loop.sh` with no exit-6 branch**: an abandoned window's marker
is alerted on and *never cleared*, which is exactly the failure the branch was added to
fix. Restart the ratchet loop before the watchdog loop and the new nightly failure mode is
armed with its only recovery disabled.

**Order (each step gated on the previous):**

1. **Reconcile the live tree's uncommitted edits first.** Preserve the intended live
   changes and review conflicts against the deployment revision. A pull/merge failure
   does not authorize discarding or stashing files beneath running processes.
2. **Verify the intended deployment files and schema are present** before restarting.
   Account for deliberate live-branch differences; an empty whole-branch diff is not a
   deployment requirement. A merged PR is not the same as code loaded by the process.
3. **Restart `watchdog_loop.sh` FIRST**, so the exit-6 consumer is live before any
   producer can create an owned marker.
4. **Then `ratchet_loop.sh`**, and only **between** polls — `tail scratchpad/ratchet_loop.log`
   for `starting daily ratchet`. Killing it mid-ratchet orphans the arena and can leave the
   pause marker held.

```bash
pgrep -af 'scripts/watchdog_loop.sh'         # step 3
kill <pid>; setsid nohup bash scripts/watchdog_loop.sh < /dev/null > /dev/null 2>&1 &

pgrep -af 'scripts/ratchet_loop.sh'          # step 4
kill <pid>; setsid nohup bash scripts/ratchet_loop.sh < /dev/null > /dev/null 2>&1 &
```

**Prove each from its own log line, never from a pid** — a new pid proves only that a
process restarted, not which file it is running.

```bash
# the watchdog half: a line only the new file can emit
grep -nE 'CLEARING ABANDONED|PAUSE-ABANDONED|AUTO-RECOVER' scratchpad/watchdog.log | tail
# the ratchet half: BOTH of these, not either
grep -n '\[pause-window\]' scratchpad/ratchet_loop.log | tail -20
grep -n 'pause marker(s) detected' /tmp/chess_training.log | tail -3
```

The `[pause-window]` lines are the wrapper announcing itself; the `pause marker(s)
detected:` line is the **trial's own** confirmation that it saw the marker and parked.
Neither alone is proof: the wrapper logs before it knows whether anything parked, and the
trial's line also appears for an operator pause.

### Env knobs

All default sane; none is set in production.

| variable | default | what it does |
|---|---|---|
| `CAE_RATCHET_PAUSE_WINDOW` | `1` | `0` runs the ratchet beside training (the pre-2026-08-09 behaviour). |
| `CAE_RATCHET_PAUSE_MAX_FAILS` | `2` | Wrapper failures (**exit 7** — 3 is the arena's no-pairs status per `ratchet_common.sh`) tolerated per calendar day before the loop stops asking for a window and takes the contended reading, so the day still gets measured. State: `data/ratchet/pause_window_fails`. |
| `CAE_PAUSE_ACK_TIMEOUT` | `1800` | Seconds to wait for `.paused_<trial>.ack` after setting the marker. On timeout it aborts **without draining** — draining with revive live is worse than not trying. |
| `CAE_PAUSE_STALE_ACK_TIMEOUT` | `180` | The shorter clock used when an ack for this trial already exists. That case provably cannot resolve (`_wait_if_paused` guards on an `announced` flag and will not re-ack), so waiting the full 1800s is 30 min of parked production per poll. |
| `CAE_PAUSE_DRAIN_TIMEOUT` | `180` | Seconds to wait for the workers to exit after SIGTERM. A survivor **aborts the job** rather than running it beside a live worker. |
| `CAE_PAUSE_POLL_SECONDS` | `5` | Poll interval for both waits. |
| `CAE_PAUSE_ALLOW_NO_WORKERS` | `0` | `1` proceeds when `pgrep` matches no workers. By default that **refuses**, before the marker: a fleet that is down and a pattern that has drifted from the workers' argv look identical here, and the second means the job runs against a full fleet and is filed as uncontended. |
| `CAE_PAUSE_JOB_KILL_TIMEOUT` | `30` | Seconds to wait after SIGTERMing the job's **process group** on an interrupt, before escalating to SIGKILL. The group, not the child: the job is a shell running the arena under `timeout`, and signalling only the child leaves the arena running. |

### A marker held by a dead window

`train_watchdog.py` reports `PAUSE-ABANDONED` (exit **6** — 5 is `CRASHED`, taken by #371) for a marker that names its owner
(`pid=`, written by `pause_window.sh`) **whose owner is gone — that alone**. Age never
clears: a live owner's marker held past `--pause-max-minutes` (default 180) only gains a
`pause_overheld` annotation on its `PAUSED-HELD` log line (2026-08-20: the old age
criterion deleted a live 10-hour window's marker at minute 185 and force-restarted
production beside the job the pause protected). `watchdog_loop.sh` removes only the
dead-owner kind: `graceful_restart.py`'s marker carries no `pid=` and is never touched,
however old. `WATCHDOG_AUTO_RECOVER=0` disables this along with stall recovery.
`recover_stall.sh` itself now refuses (exit 7) while an intentional-stop or pause marker
is present unless passed `--force`, so the by-hand path can no longer silently undo an
operator's stop or pause. To
inspect one by hand, `cat runs/pbt2_small/tune/pause.txt` — it names the pid, the start
time, and the job.

## Sequential local selfplay and learning

For an isolated local trial, `tune.distributed_stop_selfplay_before_training: true`
stops the trial's owned worker processes and per-trial inference broker after a
successful collection phase. Learning and synchronous evaluation begin only after
each process reports exit. A survivor aborts the iteration with its handles retained
for cleanup; the next collection phase recreates workers and the broker after a
successful stop. The default is `false`, and changing it requires a fresh driver
launch rather than a YAML reload.

Sequential startup defers the worker and broker until the first collection boundary,
after pause/config resolution. Each collection publishes its current model before
starting these producers. Worker seeds derive deterministically from the trial,
worker index, unchanged global `seed` and actual global collection iteration, so a
new collection gets a different random stream; a health relaunch within that same
collection gets the same seed. Ordinary streaming worker seeds and startup order
are unchanged.

This mode requires loopback server endpoints, local worker handles, no shared broker,
and `distributed_async_test_eval: false`. It verifies this trial's producers; the
operator still owns the machine-wide resource lease and must exclude unrelated GPU
jobs. `distributed_pause_selfplay_during_training` alone remains advisory.

Stopping workers uses their existing suspend/cleanup path. Unfinished games may resume
across a later model publication, as in the ordinary loop; a model tag does not prove
that every ply in such a game used one checkpoint. A single-iteration collection in a
new server/work directory avoids prior model history. This mode does not qualify
exact interrupted RL restore.

## Separate Stockfish move and label budgets

Positive `sf_move_nodes`, `sf_label_nodes_floor`, `sf_label_nodes_cap` or
`sf_label_escalate_q_gap` requires the asynchronous `StockfishPool` route. A worker uses that route only with
`--sf-workers >= 2`; driver-launched workers take this value from
`distributed_worker_sf_workers`, independently of the driver's `sf_workers`. On the
synchronous single-engine route one query is both the curriculum move and its label,
so it cannot honour a separate move budget, a label floor or cap would reach
selfplay labels only, and label escalation never runs (it re-queries pool label
futures only). `0` for all four keeps the behaviour of every single-engine checked-in
config. A positive move override is refused even when it equals the
current `sf_nodes`: later PID/live node updates can make those budgets diverge.

Where the refusal happens:

- **Launch.** A trial whose `distributed_worker_sf_workers <= 1` combines with any of
  the four keys above 0 refuses to start (`reject_sf_budget_topology`, before any
  worker is launched).
- **Live reload.** A yaml save that would create that combination, by changing either
  a budget key or `distributed_worker_sf_workers`, is declined for the keys of the
  combination that changed. The previous values are kept, a `YAML reload: ... NOT
  applied` warning lists each declined key with its attempted and kept value, and
  unrelated edits in the same save still apply. Every changed key of the combination
  is declined, even one that would be valid on its own (for example a floor added in
  the same save that drops the workers to one SF engine); save the valid part alone.
  A restart with that yaml then refuses to start.
- **Worker.** A worker on a single engine that receives such a reco (for example a
  remote worker started with `--sf-workers 1`) does not exit. It logs `NOT PLAYING:
  recommended_worker is unusable ...` at ERROR (on each change of reason, then once a
  minute) and re-polls until the reco is usable. A live floor, cap or escalation-gap
  change ends the running session the same way. Exiting would make the driver relaunch it into the
  same refusal forever.
- **Eval.** Eval games always play on one `StockfishUCI`. They zero the four keys,
  which sends the same node budgets as before: with `selfplay_fraction` 0 that route
  never read them.
- **Direct `play_batch` callers** (scripts) get a `ValueError` before any engine work.

The pool honors separate requested query budgets, but move and label queries use
the same engines and transposition tables. Ordinary queries do not clear those
tables, so expensive label searches can warm a later cheaper move search. A fixed
move node budget does not establish independent or cold opponent strength.

## The worker credential

The distributed selfplay server authenticates workers, and it binds `0.0.0.0`. The
password is **not** in any tracked file — `configs/*.yaml` carries only the username.
Resolution order (`chess_anti_engine/server/secrets.py`, first hit wins):

1. the environment variable **named by** `distributed_worker_password_env`, if the
   config sets one — explicit beats ambient, so a stray export cannot outrank it;
2. `$CAE_WORKER_PASSWORD` — the one-line step for everyone else;
3. `$CAE_WORKER_PASSWORD_FILE`, else `.secrets/worker_password` (gitignored, must not
   be group/world readable).

With all of them empty the driver **refuses to start**. That is deliberate: it
provisions an account, so an empty-password fallback would create a real login on a
public listener rather than a broken server. The boot log always names the source it
used:

```
[run_tune] worker credential source: $CAE_WORKER_PASSWORD
```

Restarting the live run onto this code is one line:

```bash
export CAE_WORKER_PASSWORD='...'   # in the shell that runs scripts/train.sh
```

The value that used to sit in the yaml is **disclosed** — it is in the git history and
stays there. Rotating it is a separate operator-gated step (task #161).

### Password policy

Passwords must be **at least 8 characters** (user policy, 2026-08-05). Enforced where a
password is *chosen* — `manage_users add` / `set-password` on all three input routes,
and volunteer self-registration — never where one is *checked*: `verify_password` is
untouched, so **existing accounts with shorter passwords keep working**, and raising the
bar cannot lock the fleet out mid-rotation. The boot path is the deliberate exception:
a short credential in the environment **warns and still boots**, because a length rule
that stops production from starting is a worse outage than the weak password it was
guarding.

```bash
export WORKER_PW='...'
PYTHONPATH=. python3 -m chess_anti_engine.server.manage_users add volunteer --password-env WORKER_PW
```

Use `--password-env`, not `--password`: an inline password is visible in `ps auxww` to
every account on the box and lands in shell history. The two are mutually exclusive —
passing both used to exit 0 having silently used the environment one, leaving you with
an account that does not accept the password you typed. `users.json` holds PBKDF2 hashes
only and is written `0600` regardless of umask — it is writable-equals-auth-bypass, not
merely readable-equals-disclosure.

## Salvage — warm-start fresh trials from past checkpoints + replay

```bash
./scripts/train.sh salvage-export --top-n 3 [--out DIR] [--metric KEY]
#   → data/salvage/<run-id>_<ts>/{manifest.json, seeds/slot_NNN/{trainer.pt,pid_state.json,replay_shards/}}

./scripts/train.sh salvage-restart data/salvage_iter37
#   stops, then starts with the pool activated via CLI flags.
#   Defaults: restore PID + full trainer state, keep GPBT-sampled LR, don't reinit volatility.
#   Toggles: --no-pid, --no-optimizer, --reinit-volatility, --donor-config.
```

Salvage is driven entirely by CLI flags (`--salvage-seed-pool-dir`,
`--salvage-restore-*`) — no yaml edit needed to activate or disable it. When to salvage:
after a bad exploit, a run that regressed, or to rebase onto a better-regret checkpoint.
A pool is a one-shot seed; once trials are past startup it plays no further role.
`./scripts/train.sh best-save | best-list` manages named good-checkpoint pools under
`data/best_pools/`.

### A resume restores everything or refuses

`--resume` from a Ray checkpoint raises `IncompleteResumeCheckpointError`, naming the
folder and each missing component, unless every component can be restored.
`tune/trainable_init.py` "Resume completeness" lists what is required and what is
optional. The exceptions:
- **A config-owned migration refuses unless acknowledged.** If the run yaml's
  `_RESUME_CONFIG_OWNED_ENCODING_KEYS` values (e.g. `aux_policy_head_dim`,
  `policy_embedding_mode`) differ from the checkpoint's, the error names each changed key
  and the tensors it would re-initialise or drop. To continue a run as it was, resume
  under a COPY of that run's own yaml. To migrate deliberately, set
  `CAE_RESUME_ACCEPT_MIGRATION=<key>,<key>` naming exactly the changed keys; a subset, a
  superset, or the variable set when nothing changed (stale) refuses. Unset it after
  the first migrated checkpoint. An accepted migration is logged at WARNING and recorded
  in `trial_meta.json` (`resume_accepted_migration`) and the result row
  (`resume_accepted_migration_keys` / `_tensors`).
- A poisoned ZClip EMA (non-finite, or a negative variance) refuses unless
  `CAE_RESUME_RESET_NONFINITE_ZCLIP=1`. That is the only override, and it is recorded in
  `trial_meta.json`.

Recovery depends on the cause:
- **A file was archived away:** copy it back into the folder.
- **An `rng_state.json` write failed:** import into a new trial from a salvage pool,
  with full trainer state. Note that `salvage-export` skips folders that hold only
  sidecars (`salvage.py:134`).

For a same-trial resume with `holdout_rows_saved > 0`, the checkpoint reader
validates `holdout.npz` before loading weights. It checks the saved row count,
input planes, policy width and replay array shapes. New checkpoints record
`holdout_sha256` in `trial_meta.json`, so substituting even a valid file of
the same size and shape fails the check. Restore the exact file from that
checkpoint. Recompressing it changes its digest.

Count-only checkpoints still receive row and shape checks. Older checkpoints
without a row marker keep their best-effort restore. A zero count excludes
any stale file. An acknowledged input plane migration validates the original
rows against the saved model and starts a new holdout if the planes change.
A deliberate capacity reduction still drops the oldest rows after validation.

Replay window, torch RNG and scheduler (since #1627):
- **Replay:** each checkpoint banks the window's identity in `replay_identity.json`:
  every shard's name and row count, oldest first, plus a SHA-256 over that list. It
  does not hash row content. Before the buffer opens, a same-trial resume checks the
  replay directory against the record. The rule is the *shape* of what survives, not
  how much was trimmed: the surviving recorded shards must be a contiguous
  newest-side suffix of the record with unchanged row counts, and any newer shards
  may follow. That covers a lowered `replay_window_max`, which trims with no new
  data. The oldest survivor alone may read 0 rows: a kill during a trim's `rmtree`
  leaves its seal unreadable, never a smaller nonzero count. It is accepted only
  when it is a real directory, a stat finds some of its files gone (`.zgroup`,
  `x/.zarray`, the seal file, or a sealed array's metadata or chunk; `priority/`
  does not count, since it may be stripped legitimately), and some other recorded
  or newer shard still holds rows. A directory reading 0 with no file provably
  missing (every file present, or a stat that failed with anything but ENOENT;
  an I/O or permission error, damage) refuses and is kept, and so does a kill
  that landed inside `priority/` with every other file intact (accept that one by
  fingerprint).
  - A recorded **link** is never left half-deleted by the trial's own trim (it
    unlinks), but its target lives elsewhere: a salvage pool (salvage seeding
    fills the old end of a new window with links) or a PBT exploit donor's live
    window. A recorded link whose target does not exist **refuses**, and the
    refusal names the link (its raw text and the path it resolves to) and the
    folders its targets are in: the owner may have deleted it, but an
    unmounted, moved, archived or repointed pool (an external mount such as
    `/mnt/e`, or the `data/salvage` symlink pointed elsewhere) gives the same
    ENOENT. Restore what the links point into, or accept the directory by
    fingerprint; the links then stay and the buffer tracks them at 0 rows, so
    the next checkpoint records them at 0. A dangling link *recorded at 0 rows*
    does not refuse again: it held nothing at that checkpoint, and the resume
    logs a WARNING naming it (the result is otherwise unchanged; it is
    `verified_no_overlap` when those links are the only recorded entries left,
    since an entry recorded at 0 rows does not count as intact). If its
    pool comes back, it reads rows again and refuses as a changed count. A link
    whose target exists but reads a changed count, 0 included, refuses too. The
    resume never removes a link.
  - A shard written **after** the checkpoint reads 0 rows legitimately only as
    a **zero-row index reservation**: `scripts/quarantine_desync_shards.py
    --apply` installs one at the top quarantined index so the buffer's next
    shard id stays above the moved shards (the buffer itself renames a shard
    into place whole, with at least one row). A reservation opens and declares
    0 rows without an error; it passes, with a WARNING naming it, so a restart
    after quarantining only shards newer than the checkpoint needs no
    acknowledgement. A newer shard that reads 0 because its read fails or files
    are gone refuses, naming it as unreadable or damaged. The exception is the
    oldest newer shard after a full rollover (no recorded shard left), when it
    is a real directory with a file provably gone and other newer shards hold
    rows: a trim killed there. That passes as `verified_no_overlap` with a
    WARNING naming it, and it is left as it is.
  - An entry under the replay directory that cannot be examined (a stat fails
    with anything but ENOENT, as in a directory that can be listed but not
    searched) refuses, naming the error, instead of ending the trial with a
    traceback. A replay directory that cannot be listed refuses as before, and
    the refusal now says so rather than only calling it emptied.
  - **The resume check never deletes or changes anything on disk.** An accepted
    half-deleted shard is left as it is, with a WARNING. The buffer's open tracks
    it at the 0 rows it reads, and its window rule trims it; its rows are never
    loaded. This holds whether the resume is verified, accepted by
    `CAE_RESUME_ACCEPT_REPLAY` or `verified_no_overlap`, and a refused resume also
    touches nothing. A half-deleted oldest *recorded* shard left this way is
    recorded: `resume_replay_short_shards` in `trial_meta.json` (a list of names)
    and in the result row (`|`-joined, with any `,` `|` `%` in a name
    percent-escaped so the column stays comma-free for `monitor_pbt.sh`; `""` when
    none). The rollover case above (the oldest shard written after the
    checkpoint, half-deleted) is not recorded there: it appears only in its
    WARNING log line, while the result row's `resume_replay_check` says
    `verified_no_overlap` (or `accepted`, when `CAE_RESUME_ACCEPT_REPLAY`
    accepted other problems).

  The resume refuses on a hole, any other changed row count (including, at the
  oldest position, a smaller nonzero count, a link whose target exists, or 0 with
  no file provably missing), a recorded link whose target does not exist that
  was recorded with rows, a newer shard reading 0 rows that is not a zero-row
  reservation (but the rollover exception above), an entry that cannot be
  examined, an unrecorded shard at or below the newest recorded index, every
  recorded shard gone (or only entries recorded at 0 rows left) with no newer
  shard holding rows, a short oldest survivor holding the only rows left, or a
  damaged record.
  When no recorded shard survives intact (only a shard recorded with rows that
  still reads them counts), the newer shards pass on index order
  alone (unless something above refuses, such as recorded links whose targets do
  not exist): the resume reports `resume_replay_check=verified_no_overlap` with a
  WARNING and removes nothing. A full rollover since the checkpoint (resuming a
  checkpoint older than one window, such as a banked revert point) looks like
  this; so does a different directory whose shard indices are all higher. Check
  which one it is before letting the run continue. A checkpoint that recorded an
  empty window reports the same label, with its own WARNING.
- **Escape hatches.** Each refusal on a mismatch prints the exact variable and value
  that accepts it (a refusal of a stale value says to unset it). Each acceptance is
  logged at WARNING and recorded in `trial_meta.json` and the result row. Leaving
  a variable set when nothing needs it refuses a same-trial resume (a stale
  value); fresh, salvage and cross-trial starts do not read these
  two. Unset either one after the first checkpoint the accepted resume writes: a
  later restart under the same value refuses as stale, or, for the replay
  fingerprint once the directory has changed, as not matching. A restart before
  that checkpoint is checked against the old record again and needs the
  directory's new fingerprint, since new shards change it.
  - `CAE_RESUME_ACCEPT_REPLAY=<fingerprint>` accepts the replay directory exactly as
    it is now (`replay_identity.directory_fingerprint`). Recorded as
    `resume_accepted_replay` and `resume_replay_accepted_fingerprint`.
  - `CAE_RESUME_ACCEPT_RNG_RESET=1` accepts a CUDA resume that cannot install the
    recorded torch generator state. Recorded as `resume_accepted_rng_reset` and
    `resume_torch_rng=accepted_reset`.
- **torch RNG:** `trainer.pt` saves torch's CPU generator state, plus CUDA when CUDA
  is initialised. Only a same-trial resume installs it; a warm start keeps its own
  seed. A **CPU** resume of a GPU checkpoint installs the CPU state and skips the
  CUDA states with a WARNING (`resume_torch_rng=cpu_only_cuda_skipped`). A **CUDA**
  resume that cannot install them refuses. A CUDA resume of a checkpoint that
  recorded no CUDA state (written by a process that never initialised CUDA)
  installs the CPU state, and the CUDA generators continue from this process's
  seed, with a WARNING (`resume_torch_rng=cpu_only_cuda_unrecorded`).
- **Scheduler:** the entry must carry the fields its position depends on (sqrt-release:
  `base_lrs`, `_last_lr`, `last_epoch`; cosine: `last_epoch`, `T_cur`, `T_i`, `T_0`,
  `T_mult`, `eta_min`, `base_lrs`, `_last_lr`), the recorded `scheduler_class` must
  match, and those fields must load back equal. Other keys that differ (torch's
  private bookkeeping, which changes between versions) produce a WARNING.
- Checkpoints written before #1627 resume as before, with a WARNING. The result row
  reports `resume_replay_check` (`verified` / `verified_no_overlap` / `accepted` /
  `unrecorded` / `not_checked`), `resume_replay_shards_trimmed`,
  `resume_replay_shards_newer`,
  `resume_replay_accepted_fingerprint` and `resume_torch_rng`.

**Clearing a restart with a strict CPU resume.** Run this before restarting a run
on new code, as #1653 did for live checkpoint 727. It changes neither the
checkpoint folder nor the replay directory:
1. Build a scratch checkpoint folder. Copy in the sidecars (`trial_meta.json`,
   `pid_state.json`, `rng_state.json`, and `replay_identity.json` when present) from
   `<trial>/checkpoint_NNNNNN/`. Symlink `trainer.pt` and `holdout.npz` from wherever
   they live (for 727, the external archive named in the live tree's
   `docs/nvme_archive_20260917.md`). Symlinks keep the source read-only.
2. Copy the run's yaml.
3. Under `CUDA_VISIBLE_DEVICES=`, run a script that does what `train_trial` does, then
   prints the step, the equal-tensor count and every `CheckpointLoadReport` field:
   build `TrialConfig` from the copied yaml, rebuild the model with
   `resume_model_config_from_arch(peek_checkpoint_arch(ckpt), ...)`, construct
   `Trainer(model, model_config=..., **trainer_kwargs_from_config(config |
   {"device": "cpu", "use_compile": False}, log_dir=<scratch>))`, and call
   `_restore_checkpoint_or_salvage(..., trial_id=<owner_trial_id>, ckpt=<scratch dir>)`.
   `scripts/strict_resume.py <scratch ckpt dir> <yaml copy>` does exactly this. It
   exits 0 when the restore passes, 3 when the resume refuses and 4 when the
   replay check below refuses as the resume would; any other nonzero status (1
   for an uncaught error, 2 for rejected arguments) is a failure of the script,
   not a verdict. Its `--resave-dir <new folder>` writes the restored trainer with
   this checkout's `Trainer.save` into a folder that does not exist yet or is
   empty and is not inside the checkpoint folder; it refuses anything else, the
   checkpoint folder included.
4. To check the replay record, pass `--replay-dir <the trial's replay directory>`
   to that script, or call `verify_replay_identity(<replay dir>, <the parsed
   replay_identity.json>)` yourself. It is read-only (shard names, sealed row
   counts and stats), so it is safe against the live directory; against a running
   trial a concurrent trim can make it report a shard that the trial is deleting.
   The script prints a `WARNING:` line for no overlap, for a `half_deleted`
   shard (which the resume leaves in place: the resume check never deletes),
   for a half-deleted shard after a full rollover, for dangling links recorded
   at 0 rows and for zero-row reservations. It reads `CAE_RESUME_ACCEPT_REPLAY`
   as the resume does: a value naming the directory's current fingerprint
   accepts its problems (exit 0, with a WARNING), and a wrong or stale value
   exits 4. Every refusal on replay problems prints the value that would accept
   the directory as it is (a stale value is refused without one: unset it).
   Never point the real buffer at a live directory: opening it trims.

Still unguarded:
- replay shard *contents* (a shard replaced by one with the same name and row count
  passes; only names and row counts are banked)
- a replay directory with no recorded shard left whose shards all sit above the
  checkpoint's newest recorded index: it passes as a full rollover
  (`verified_no_overlap`, with a WARNING), because index order is all that ties
  it to the record
- a crashed trim whose `rmtree` removed the seal file and every remaining array's
  seal attribute but left `.zgroup` and `x/.zarray`: the shard reads its full
  declared count, passes as intact, and the buffer tracks it (as before #1653).
  So does one that removed only the shard's root `.zattrs`, which the seal does
  not cover: the shard then loads without its encoding markers (input history
  encoding, rep-fix), which live only there. One that removed only `priority/`
  also reads the full count, harmlessly: its rows stay readable
- the half-deleted evidence trusts ENOENT: on a filesystem that reports a failed
  lookup as ENOENT (some network FUSE mounts) an intact oldest shard could be
  accepted as an unfinished trim. It would then be tracked at the 0 rows it reads,
  as the buffer would do anyway. Nothing is deleted either way
- same-shaped holdout substitutions in checkpoints predating `holdout_sha256`
- PID values clamped into the live bounds on load
- `best/` and `gate_state.json`

## Blind-spot FEN seeding — the active data lever

Seeds selfplay openings from positions the net misplays. The active list is
`selfplay.opening_fen_list_path` in the live yaml, delivered via the server dole
(`opening_fen_dole_per_iter`), selfplay-only and PID-safe. The path is live-reloaded —
no restart to change lists.

**Removal is automatic.** `scripts/blindspot_retire_step.py` (run on cadence by the
monitor_fen loop) retires seeds after 2 consecutive AWARE reads, runs probation re-feed
on retirees that regress, writes a new versioned list, and repoints the yaml itself.
Don't hand-edit the active list for removals.

**Feeding new seeds is a manual, data-affecting change.** Record its hypothesis and
readout plan in an [experiment record](experiments/README.md), keeping one
data-affecting change per readout window where practical.

```bash
PYTHONPATH=. python3 scripts/blindspot_feed_step.py --batch <vetted-file> --tag <label>
```

It dedupes against the active pool and the retired store, writes a fresh versioned file,
validates, and repoints the yaml. `--dry-run` first. Loader caches are path-keyed —
**never edit a list in place**. Per-seed dose control via `# weight=N` line markers.

New seed material comes from mining external-match losses
(`scripts/mine_blindspot_seeds.py --pgn`; default bakes blunder + deep-SF first-refute
ply into the seed — `--no-append-refute-ply` for bare blind-spot terminals). `--existing`
is for incremental *new-hole* growth only: dedup keys the pre-blunder blind-spot for both
bare and post-refute lines, so a bare list there will not re-emit upgraded seeds for those
holes. To upgrade known bare holes, re-mine from PGN without them in `--existing`, write a
new versioned list, and feed it as a replacement — vetting/gating still applies.

## Volunteer workers — registration and bans

⚑ **Before admitting anyone, read [`volunteer_readiness.md`](volunteer_readiness.md).** It lists five open blockers (transport, unauthenticated asset downloads, unbounded `priority`, bans that never reach the trainer, unsigned self-update), each with options and a recommendation awaiting the owner's choice.

The server can accept workers from people who are not you. It is **off by
default** and stays off until someone flips it:

```yaml
tune:
  worker_self_register: true                # DEFAULT false
  worker_self_register_max_accounts: 150    # REQUIRED with the flag (#410)
```

**The flag is refused without a global account cap** — at yaml load (fatal at
launch; a live reload carrying it is rejected whole), by the driver before it
spawns the server, and by `create_app`. The cap counts **every** account in
`users.json` (admin-created and disabled ones included, because each is a
retention bucket); once that count reaches the cap, an unknown username gets
**403 `self-registration closed`** and is charged a failed sign-in. The check is
made under the same locks as the write, so two registrations racing at cap−1
cannot both succeed. The cap must be **below every retention entry ceiling**
(`quarantine_max_entries` 200, `arena_max_entries` 5000) — see the storage-budget
residual below for why the inequality, not the cap, is the fix. The admin CLI is
not capped. **Disable an abusive account, never hand-delete it from `users.json`:**
deleting frees a cap slot but leaves that user's retention buckets
(`quarantine/*/<username>/` and `arena_inbox/<username>/` under the server root and
every `trials/<id>/`) on disk, so buckets can exceed cap + 1; if you must delete,
remove those bucket directories in the same step.

**Restart-gated, and not a live reload.** `create_app` captures the flag once,
and the driver bakes `--worker-self-register` into the server's command line at
launch, so it takes a full `run.py` restart to change — not a trial restart.
The key is in the yaml allowlist, so adding it does not break the all-or-nothing
live-reload validator; setting it on a running server simply does nothing until
the next restart. The first server log line tells you which world you are in:

```
worker self-registration is disabled (unknown usernames are refused)
worker self-registration is ENABLED (unknown usernames will create accounts, up to 150 accounts in total)
```

**Trust on first use.** With the flag on, the first client to present an unknown
username creates that account, and every later use of the name requires the same
password. Only PBKDF2 material is stored — never the plaintext.

If two clients first-connect on the same name at once, one registers and the other is
verified against what was just stored: **losing the race is an ordinary sign-in, not a
free pass.** Two workers deployed with the same shared credential both get in; a client
racing a name with a different password gets 401 and is charged a failed sign-in.

**`users.json` is locked across processes.** `manage_users` and the server both write it
(the server only for self-registration), so every read-modify-write takes an `flock` on
`users.json.lock` first. Without it, a `manage_users disable` landing inside a
registration was written back out of the copy loaded before it — the CLI exited 0 and the
revoked worker kept uploading. If the lock is held past 10s the server answers **503
`users db busy, retry`** rather than writing unlocked, and the CLI says which pid holds
it. The kernel releases an `flock` when its holder dies, so there is no stale lock to
clear after a crash.

A corrupt or wrong-shaped `bans.json` **fails open** — nobody is banned — because a LAN
fleet must not lose its server to a bad ban file. It now logs a WARNING saying so; an
absent file stays silent, since that is the normal case.

When present, `usernames` and `ips` must be JSON arrays. A non-array value in
either field invalidates the whole ban list, with the same warning and fail-open
behavior; the other field is not partially applied. Existing list-entry string
conversion and optional `notes` handling are unchanged. Authentication and
`list-bans` use this read fallback until the operator repairs the file.

Modifying commands (`ban` and `unban`) instead refuse unreadable, corrupt or
wrong-shaped existing policy with a nonzero exit, leaving its bytes untouched.
They must not save an empty read fallback and permanently discard valid bans or
notes from another field. Repair the file before retrying. An absent file remains
a valid empty policy, so the first `ban` can create it normally.

**Minimum 8 characters** (the same policy as `manage_users`, from the same
`auth.check_new_password`). A shorter one is refused **400**, not 401 — the
credential is not wrong, it is unacceptable, and a 401 would send the client
into a retry loop with the same password. It does not count against the
failed-sign-in throttle either, so a volunteer cannot lock themselves out with a
typo. Accounts that already exist with shorter passwords keep working: the rule
is on setting, not on checking.

**There is no password reset, by design.** A volunteer who forgets theirs
registers a new name. That removes the entire account-recovery surface, which is
the part of a volunteer auth system that actually gets abused.

**Throttles.** Per IP: 5 new accounts per hour, and 20 failed sign-ins per 5
minutes (cleared by a success, so a worker that fixes its credential is not held
out by its own retries). These are in-memory and therefore depend on uvicorn
staying single-process — see the A18 note; adding uvicorn workers would silently
multiply every limit by the worker count.

**A quarantined shard's `.reason.txt`** now carries the server's machine-readable
`reason_code` after the human reason (`... (reason_code=worker_too_old)`), so a rejection
can be classified without parsing prose that is free to change.

### Ingest invariants and storage budgets

The server checks a shard's counter metadata for internal consistency before
accepting it, and **rejects terminally** on a violation (`rejected: true`, not a
retryable non-200) — an arithmetic inconsistency is a permanent property of
those bytes, so a retry would resend the same bad shard forever.

⚑ **This is corruption detection, not authentication.** A worker that wants to
forge these numbers can forge a self-consistent set, and there is no trusted
server-side source to check them against — the server never sees a game. What it
buys is that the *least*-protected channel stops being *silently* wrong: the
arrays are Blosc/zstd compressed so a corrupt block fails loudly, while `.zattrs`
is plain JSON where a flipped digit stays valid JSON with a wrong number — and
`wins`/`draws`/`losses` become the PID's curriculum winrate.

⚑ **Two predicates are deliberately NOT enforced**, and both look obvious:

- `wins + draws + losses == games` — **wrong**. `selfplay/finalize.py` counts
  W/D/L only for curriculum games (`not is_sp`) that are not blind-spot seeds
  (`not source.startswith("fenlist")`, since seeds force the net onto the losing
  seat and would drag the PID). Any shard with selfplay or seeded games has a
  strict inequality. This equality would reject nearly every real shard.
- `games <= positions` — **wrong**. diff-focus filtering can drop every position
  of a game.

Both are pinned as false-positive controls in `tests/test_shard_meta_invariants.py`
so they do not get "fixed" back in.

Storage budgets (all `create_app` parameters, all defaulted):

| knob | default | bounds |
|---|---|---|
| `quarantine_max_bytes` / `quarantine_max_entries` | 4 GiB / 200 | retained invalid uploads |
| `arena_max_body_bytes` | 1 MiB | one arena result body |
| `arena_max_bytes` / `arena_max_entries` | 256 MiB / 5000 | whole arena sink |

Each budget is **ONE GLOBAL CEILING for the whole sink**, across every user and
trial — that is the only thing bounding disk. Renamed from `arena_user_max_*` in
#407 precisely because it is no longer per user: a per-user budget's ceiling is
`users × budget`, and `worker_self_register` makes the user count caller-controlled,
so the "per-user arena inbox" this table used to describe had no bound at all.

Eviction is **largest-bucket-first, oldest-first within it** — the oldest entry of
whichever user currently holds the most, measured in whichever dimension is over
(bytes when the byte ceiling binds, entries when the count one does). Oldest-first
globally, which this said until #407, made the sweep a diagnostic-destruction
primitive: any one worker's flood evicted every other worker's evidence. Fairness
here is the choice of victim under the ceiling, **not** a second quota — with a
single bucket the behaviour is still exactly oldest-first.

Newest-worth-keeping is still the rationale within a bucket: a quarantined shard
diagnoses a defect happening *now*. Entry counts are bounded as well as bytes
because the growth mode is many small unique files — a byte budget alone lets an
account burn inodes.

⚑ **Closed by the account cap (#410), and only because of the inequality.**
Because the ceiling is a fixed entry count, more buckets than that count force
someone to hold zero, and largest-first zeroes the legitimate heavy user first
(measured in #407: 5 minted accounts took a victim to **0 retained**). Self-
registration now requires `worker_self_register_max_accounts`, and the server
refuses to start unless it is `< quarantine_max_entries` and `< arena_max_entries`.
Buckets are then at most cap + 1 (the unattributed legacy bucket) ≤ ceiling, so
every bucket keeps at least one entry. `tests/test_shard_meta_invariants.py` pins
both halves: the victim-zero reproduction (accounts provisioned by an admin, which
the cap does not limit) and the capped self-registration case where it no longer
holds. An operator who admin-creates more accounts than the ceiling re-opens it
deliberately.

### Requiring a lease for uploads

```yaml
tune:
  require_worker_lease: true   # DEFAULT false
```

⚑⚑ **Do NOT set this on the in-tree fleet — it takes ingest to ZERO.** The
driver launches every worker with `--trial-id`, which sets `fixed_trial_id`,
which skips lease negotiation entirely. A driver-launched worker therefore
*structurally* never obtains or sends a lease id and is refused **403 on every
upload, forever**. Measured on this server: 821,818 uploads, zero leases ever
issued, one `/v1/lease_trial` request and it was a 401.

It is restart-gated like `worker_self_register`, so it detonates only after a
full `run.py` restart — and then the trainer starves against
`distributed_wait_timeout_seconds`. It is for a volunteer deployment whose
workers negotiate their own leases.

**Independently of the flag**, a lease id that IS supplied must now belong to
the authenticated account, be unexpired, and match the route's trial. Today's
driver-launched workers send none, so this is inert on the in-tree fleet.

⚑ **A lease is attribution, NOT trial isolation.** `/v1/lease_trial` honours the
caller's requested trial whenever it names a *published* trial, so an
authenticated worker still chooses its own assignment and then passes the
upload check legitimately. What the lease buys is that an upload is tied to an
issued, expiring, named grant that can be revoked — not a restriction on which
trial a worker can reach. Production publishes one trial, so the set it may
choose from is a singleton; this only becomes a real question if multi-trial
PBT is ever exposed to untrusted volunteers, and closing it then means making
the server assign the trial instead of honouring the request.

### Cleartext transport

The worker refuses `http://` to a **non-loopback** server and exits, because
HTTP Basic sends a reusable credential on every request and the same channel
carries the manifest sha256 that is the only integrity check on the model
checkpoint. Loopback is exempt, which is what the driver hands in-tree workers
(`distributed_server_host: 0.0.0.0` resolves to `http://127.0.0.1:<port>`).

⚑ **An off-box LAN worker will refuse to start.** `configs/pbt2_small.yaml`
publishes `distributed_server_public_url: http://192.168.1.212:45453`, and that
is exactly the shape the guard rejects. Until the server speaks TLS, start such
workers with `--allow-cleartext-http` (or `allow_cleartext_http: true` in
`worker.yaml`).

### Banning someone

```bash
PYTHONPATH=. python3 -m chess_anti_engine.server.manage_users \
    --users-db runs/pbt2_small/server/users.json \
    ban --username spammer --ip 203.0.113.7 --reason "uploading garbage"

PYTHONPATH=. python3 -m chess_anti_engine.server.manage_users \
    --users-db runs/pbt2_small/server/users.json list-bans
```

`unban` takes the same flags. Bans live in `bans.json` beside `users.json` (so
under `runs/`, untracked), are enforced at authentication — one ban costs the
identity every authenticated route at once — and take effect on the **next
request**, with no server restart.

Ban the **IP as well as the username** when the flag is on. A username-only ban
against trust-on-first-use just means they register a new name.

`ban` is not `disable`. `disable` is for an account you created and control;
`ban` is for a volunteer identity, and it is checked before any password work,
so a banned client cannot spend the server's PBKDF2 budget.

### Quarantining a banned volunteer's shards

**A ban is not retroactive** — it stops future uploads and leaves everything
already ingested in place.

**Read `contributors`, not `username`.** `username` on a shard the server
compacted is `server_compactor` — the compactor merges several uploaders, so no
single one owns the output — and reading it was the documented procedure until
2026-08-12, which meant a ban had nothing left on disk to act on. Compacted
shards now carry a `contributors` list of
`{"username", "start", "count"}` entries over the shard's own row order, so one
contributor's rows can be excised instead of the whole shard being discarded.
⚑ **Trust `username`/`contributors` only when `provenance_verified` is true.**
The server stamps both from the **authenticated** account — never from the
uploader's own claim, or one volunteer could aim your ban at another — and sets
`provenance_verified: true` at the same time. It also **clears** any
`contributors` list the uploader shipped — that field is server-owned, so on a
raw single-uploader shard anything present came out of the tarball.

⚑ **The marker alone is not the evidence — the server-side watermark is.**
`.zattrs` travels *inside* the uploaded tarball, so a shard staged by a server
from **before 2026-08-12** carries whatever the uploader wrote there, and that
includes a hand-written `provenance_verified: true` next to someone else's
name. Nothing inside such a shard can be checked, because it predates the code
doing the checking. On its first boot after that date the server therefore
writes `<server-root>/provenance_migration.json`, recording every shard already
staged; those are re-seeded with a `null` contributor no matter what their
attrs claim, and only shards that arrived afterwards — and so went through the
stamp — are attributable. A null is honest; a possibly-wrong name gets the
wrong person quarantined.

Do not delete that file. If it goes missing the server re-snapshots on the next
boot, which marks the *then-pending* shards legacy and loses their attribution
— safe, but lossy.

The read is:

```python
if not attrs.get("provenance_verified"):
    continue                      # unverifiable; do not attribute to anyone
rows = attrs.get("contributors") or [
    {"username": attrs.get("username"), "start": 0, "count": attrs["positions"]}
]
rows = [r for r in rows if r["username"] is not None]
```

`contributors` is absent on raw single-uploader shards, where `username` is
still the answer. ⚑ Note the **last** line: a re-seeded shard can produce
`[{"username": None, ...}]`, which is a *truthy* list, so `contributors or …`
will NOT fall through to `username` — filter the nulls or the predicate gets
`None` handed to it.

Use the existing tooling rather than writing new tooling:

- `scripts/quarantine_desync_shards.py` already builds a quarantine **manifest**
  from a predicate over shards, and `scripts/build_era_probe_set.py` refuses any
  shard a manifest names — so a manifest is the mechanism a downstream consumer
  already honours. Point its predicate at the banned name using the
  `contributors`-then-`username` read above. ⚑ The predicate is shard-level, so
  it quarantines whole shards; the row ranges are recorded so a future
  row-exact excision tool has what it needs, but that tool does not exist yet.
- The server also maintains `<server_root>/quarantine/`, with client reports
  under `quarantine/client_reports/` from `/v1/report_bad_shard`.

If the shards are already in the replay window, the window ages them out on its
own schedule — quarantining stops them being re-drawn and re-shared, it does not
un-train them.

## UCI search options (match play)

The engine (`python -m chess_anti_engine.uci`) exposes its search parameters as
UCI options, so a TCEC-style config, cutechess-cli, or Arena can set them
without a code change. Every option below **except `MinibatchSize`** is also a
CLI flag on the same module; the UCI name and the flag set the same field.
`MinibatchSize` is UCI-only — `run_gumbel_root_many_c(target_batch=...)` starts
at the C-side default of 0 and only a `setoption` moves it, so there is no
`--minibatch-size` and passing one is an `unrecognized arguments` error. The
map that decides this is `_SEARCH_OPTION_ARG` in `uci/__main__.py`, and a
`None` there is asserted against the real parser
(`test_every_registry_option_has_a_named_startup_source`), so this paragraph
cannot drift from the code without a test going red.

**The rule this surface is built around: an option that cannot take effect is
never silently accepted.** The engine has five search paths and most knobs are
live on only some of them — `c_puct` and the `fpu_*` family are structurally
inert in a Gumbel search (`GumbelConfig.full_tree=True` makes the PUCT descent
unreachable), and the Gumbel shape knobs are equally inert on the PUCT paths
(`pucv`, `pucv_pool`). So a `setoption` that lands on a knob the *live* path cannot read is
accepted, applied to the config, and reported:

```
info string CPuct set to 2.5 — NO EFFECT on the live search: CPuct does not
reach the gumbel path (classic single-thread Gumbel ...). Use `searchconfig`
to see every realized value.
```

### Reading back what the engine actually used

```
searchconfig
```

A non-spec command (no GUI sends it) that dumps every registered parameter with
its realized value and a LIVE/INERT verdict for the path that will actually
run:

```
info string searchconfig path=gumbel (classic single-thread Gumbel (UseVL off)) devices=1
info string searchconfig PolicyTemperature = 1.0 [LIVE]
info string searchconfig CScale = 0.025 [LIVE]
info string searchconfig CPuct = 1.75 [INERT] — CPuct does not reach the gumbel path (...)
info string searchconfig QVisitExpRoot = -1.0 [BRANCH] — every value < 0 is the same search: ...
info string searchconfig 15 live, 1 branch-pinned, 4 inert on path=gumbel
```

The path is read off the **live worker**, not off the options: `UseVL true`
against an evaluator without the slot API is accepted and then falls through to
classic Gumbel, and an options-derived answer would report a path that never
ran. Values come from `SearchWorker.realized_search_values()` — the same
objects the search reads, which for the PUCT family means the installed pool's
or chunker's own config and **not** the shared `GumbelConfig` a `setoption`
writes. That distinction is the difference between evidence and a restatement
of the request: sourced from the shared config, the readback printed
`CPuct = 99.0 [LIVE]` byte-identically whether or not the rebuild that delivers
it had run. Neuter the rebuild today and `searchconfig` says `CPuct = 2.5
[LIVE]` — the value the threads are descending on.

### Which path is live

| path | selected by | search |
|---|---|---|
| `gumbel` | `UseVL false`, one device (`SearchWalkers` is ignored: any value runs as 1, #1786) | classic single-thread Gumbel C |
| `rpg` | `SearchParallel gumbel` + ≥2 devices | root-parallel Gumbel; Gumbel at the root, PUCT below it |
| `pucv` | `UseVL true` (+ slot-API evaluator) | single-thread batched-VL PUCT (at small node budgets read "`UseVL` at small node budgets" in `docs/TCEC_SETUP.md` first) |
| `pucv_pool` | `UseMultiGpuPUCV true` + ≥2 devices | multi-GPU shared-tree PUCT |

### The options

Floats use `type string` (UCI has no float type — lc0's `PolicyTemperature`
convention) and are parsed and range-checked by the engine; an out-of-range or
unparseable value is refused with an `info string` and the previous value is
kept. Defaults are advertised from the value the worker was actually built
with, not a retyped constant.

That holds for the **first** `uci` too, which is the only one most GUIs send.
`uci` is answered on the reader thread from `startup_options` while the model
is still loading on the build thread, so the worker → options copy at the end
of `_build_engine` lands *after* the handshake a GUI sees. Until 2026-08-09 the
first handshake therefore advertised the registry defaults: launching with
`--c-scale 0.077 --topk 9 --policy-temp 1.5 --chunk-sims 777` advertised
`0.025 / 32 / 1.0 / 2048`, and only a second `uci` reported the truth.
`_startup_engine_options` now seeds the whole surface from the parsed CLI
before the build thread starts (`_SEARCH_OPTION_ARG` maps every registry field
to its argparse `dest`, and refuses to run if one is missing), and the copy
`_build_engine` takes is deferred until after the multi-GPU / RPG pool
installs, because `realized_search_values()` reads the PUCT family off the
installed descent object. `searchconfig` remains the authority for what a
*running* search is using.

| option | type | range | default | live on | notes |
|---|---|---|---|---|---|
| `PolicyTemperature` | string | 0.5 – 5.0 | 1.0 | gumbel, rpg | prior temperature (logits/T); >1 softens. **Costs search time when ≠ 1.0 — see below.** |
| `CScale` | string | 1e-4 – 100 | 0.025 | gumbel; rpg only if `CScaleRoot < 0` | descent value-transform scale |
| `CVisit` | string | 0 – 1e5 | 50.0 | gumbel; rpg only if `CVisitRoot < 0` | descent transform floor |
| `CScaleRoot` | string | -1 – 1000 | 7.0 | gumbel, rpg | root-only c_scale; <0 = use `CScale` |
| `CVisitRoot` | string | -1 – 1e5 | 900.0 | gumbel, rpg | root-only c_visit; <0 = use `CVisit` |
| `QVisitExpRoot` | string | -10 – 99 | -1.0 | gumbel, rpg — reported **`[BRANCH]`**, not INERT; see below | <0 = log root (sim-invariant); ≥90 = LINEAR root (exponent 1.0) |
| `HalvingDiv` | spin | 2 – 8 | 2 | gumbel, rpg | sequential-halving divisor |
| `Topk` | spin | 2 – 256 | 32 | gumbel, rpg | root candidates |
| `GumbelScale` | string | 0 – 5 | 0.0 | gumbel, rpg | root Gumbel-noise strength; 0 = deterministic |
| `HistoryFill` | check | | true | all, on nets with an lc0_root history encoding | missing history frames show the oldest known position; false = empty, as before 2026-12-25 |
| `ChunkSims` | spin | 32 – 131072 | 2048 | all | sims per search chunk (max = the int32 tree-id headroom, 2^25 nodes / 256 per sim) |
| `VLossWeight` | spin | 0 – 64 | 3 | all | virtual loss on in-flight leaves |
| `MinibatchSize` | spin | 0 – 8192 | 0 | **gumbel only** | C-side leaf-flush target; 0 = C default |
| `CPuct` | string | 1e-4 – 100 | 1.75 | pucv, pucv_pool, rpg | PUCT exploration constant |
| `CPuctFactor` | string | 0 – 100 | 3.89 | pucv, pucv_pool, rpg | 0 = fixed CPuct |
| `CPuctBase` | string | 1 – 1e9 | 38739.0 | pucv, pucv_pool, rpg | log((N+base)/base) |
| `FpuReduction` | string | -10 – 10 | 0.33 | pucv, pucv_pool, rpg | first-play-urgency reduction |

**Removed 2026-08-23: `QVisitExp`, `QVisitFloor`, `QGlobalScale`.** They drove
three DESCENT value-transform knobs on `GumbelConfig` that were never promoted —
absent from every config in this repo and from `PLAY_SEARCH_DEFAULTS`, sweep
leftovers from the root/descent split work. The axis that DID pay off is the
separate ROOT family (`CScaleRoot` / `CVisitRoot` / `QVisitExpRoot`), which is
untouched and is what production PLAY runs as the log root. The descent
transform is now fixed linear, which is the search every config here was already
running. A GUI still sending one of the three gets the normal unknown-option
handling instead of an option that pretended to tune something.

Names match `scripts/arena_standard.py --cand-gumbel` / `--ref-gumbel` field
names with the underscores removed and CamelCased (`c_scale` → `CScale`,
`q_visit_exp_root` → `QVisitExpRoot`), so a shape tuned in an arena transfers to
a UCI config by transliteration. The arena keeps snake_case because those flags
address `GumbelConfig` fields directly; the UCI side follows lc0's CamelCase.

**⚑ One exception, and it is the knob you are most likely to be transferring:
`policy_temp` → `PolicyTemperature`, not `PolicyTemp`.** The name follows lc0's,
which spells it out. This matters because unknown `setoption` names are ignored
in silence (the lc0/Stockfish convention, kept deliberately — see the rule
above), so `setoption name PolicyTemp value 2.5` prints nothing and the whole
match runs at 1.0. Measured:

```
setoption name PolicyTemp value 2.5          -> (no output)   policy_temp stays 1.0
setoption name PolicyTemperature value 2.5   -> info string PolicyTemperature set to 2.5
```

Transliterate mechanically for every other field; check this one by eye, or
send the `searchconfig` command — the readback prints every registered name and
its realized value, so a knob you cannot find in that dump is a knob the engine
will never hear you set.

### `QVisitExpRoot` is branch-pinned, not inert — and the readback says which

`searchconfig` reports this one `[BRANCH]`, counted separately from `[INERT]`.
The distinction is load-bearing and was got wrong once already.

- `[LIVE]` means **a `setoption` you send right now changes the next search** —
  not merely that the path *would* read the field if it were rebuilt. See
  "A `[LIVE]` row is a promise about `setoption`" below; it was false for four
  rows on the default path, and it is a test now.
- `[INERT]` means **the path cannot read this option at all** — `CPuct` under
  classic Gumbel. No value of it matters, and no companion knob rescues it.
- `[BRANCH]` means **the option does reach the search and does change it**, but
  the current value sits inside a branch whose members are all equivalent.

#### A `[LIVE]` row is a promise about `setoption`, not about the CLI

Three of the paths run a PUCT descent that reads `CPuct` / `CPuctFactor` /
`CPuctBase` / `FpuReduction` off a config **snapshotted when the helper was
built** — `PucvChunker._c_puct` / `._fpu_red` at chunker construction, and the
pools at pool construction. Assigning the shared `GumbelConfig` field therefore
does *not* reach those descents, so `Engine._sync_cpuct_to_worker` rebuilds
whichever helper is installed: `_reinstall_rpg_if_active` for `rpg`,
`_install_multi_gpu_pucv_pool` for `pucv_pool`, and
`SearchWorker.rebuild_puct_helpers` for `pucv`. (The fourth, the `walker` pool,
was deleted in #1786.)

That last branch did not exist until 2026-08-09, and on the then-shipped default
(`--walkers default=2` → the walker pool, deleted in #1786; the default is
`gumbel` since 2026-11) the engine printed `FpuReduction set to 9.0`
and `searchconfig FpuReduction = 9.0 [LIVE]` while the pool kept descending on
`1.2`. Worse than dead: the dropped value landed **later**, whenever the next
unrelated option happened to rebuild — on the `pucv` path a subsequent
`VLossWeight 4` moved the tree `7024 → 4269` because an `FpuReduction` from
three commands earlier finally took effect, with no readback showing the
difference.

The guard is behavioural, not a predicate check:
`test_the_puct_family_reaches_the_pucv_descent_through_a_setoption` requires a
`setoption` to produce the **same** search the value produces at construction
(with the construction-time delivery asserted first, so a blind ruler cannot
pass it), and deleting either rebuild branch turns it red. `rpg` cannot be
driven behaviourally without ≥2 devices and is a stated gap, covered by
inspection only.

**What a `[LIVE]` row does not promise: that the change is retroactive.** A
`CPuct` / `FpuReduction` `setoption` mid-game keeps the search tree, so until
the tree turns over the search is a hybrid of both settings rather than the one
just configured. Measured on `pucv`, two `go`s with the tree reused:

| arm | second `go` |
|---|---|
| default throughout | `(1921, 14753)` |
| `c_puct=99` from construction | `(1921, 15144)` |
| default `go`, then `setoption CPuct 99`, then `go` | `(1921, 15094)` |

The third matches neither, because the visits already banked were bought by the
old constant. Keeping the tree is the deliberate choice — discarding a game or
ponder tree to honour a `setoption` is the worse failure, and at handshake time
(the TCEC/cutechess case) the tree is empty and the question does not arise.
Note the asymmetry with the row above it in `searchconfig`: `VLossWeight` *does*
reset the tree, because vloss-adjusted `Q` is not comparable across weights.
`test_a_mid_tree_puct_change_keeps_the_tree_and_is_a_hybrid` pins the decision
in both directions.

`VLossWeight`'s delivery on the `pucv` path (`UseVL`) rests entirely on the
chunker rebuild inside `SearchWorker.set_vloss_weight` (`_rebuild_classic_helpers`;
the classic Gumbel chunk takes the weight per call). The
`_reinstall_configured_search_path()` that `_apply_search_option` calls next
*looks* like a second cover and is not: with `search_parallel="pucv"`,
multi-GPU off and not leaving Gumbel, that method falls through every branch
and does nothing. Measured with the rebuild removed (on the walker pool, the
shipped default until 2026-11, deleted in #1786) — the engine printed
`VLossWeight set to 17` while the pool's vloss weight and `searchconfig` both
stayed at 3. `MinibatchSize` has the matching one-liner:
it reshapes the leaf batch the cudagraph was captured at, so it sets
`_warmup_dirty` and the next idle `isready` re-captures **before** the clock
starts. Both are pinned behaviourally
(`test_vloss_weight_reaches_the_pucv_chunker`,
`test_minibatch_size_marks_the_captured_cudagraph_stale`).

`QVisitExpRoot` is the second kind, and its arms are exact — read off the C, no
threshold, nothing fitted:

| current value | what the C does | what is pinned |
|---|---|---|
| `< 0` (the shipped `-1.0`) | log root: `CScaleRoot·log1p(CVisitRoot + max_visit)` (`_mcts_tree.c:1498`) | the expression **does not contain the exponent**; only its sign chose the branch, so every negative value is one search |
| `>= 90` | LINEAR root sentinel: the exponent resolves to `1.0` (`:3947`, reading the literal `gumbel_c` passes for the deleted `q_visit_exp`) | every value in [90, 99] is one search |
| `0 … 90` | power root: `CScaleRoot·(CVisitRoot + max_visit^exp)` (`:1500-1504`) | the exponent is *added to* `CVisitRoot`, so at `CVisitRoot >> max_visit^exp` it moves `q_scale` very little |

**Crossing a boundary changes the search, and the engine must never call that
"no effect".** At `CScaleRoot=0.05`, `QVisitExpRoot -1.0 → 1.0` moves the best
root action 306 → 553 and the tree 8037 → 7764.

#### ⚑ A withdrawn claim, recorded because it was wrong in the dangerous direction

An earlier revision of this section reported `QVisitExpRoot` `[INERT]` using a
`q_scale`-versus-prior-span bound, and claimed the bound "under-fires rather
than over-fires" and "never calls a working knob dead". **Both claims were
false.** The engine printed `NO EFFECT on the live search` for the 306 → 553
transition above; the reverse direction printed *"Only crossing to >= 0 can
change anything"* having just crossed from `>= 0`.

The mechanism, for anyone tempted to retune rather than remove such a bound: two
root transforms differ **only** by the scalar `q_scale` — the normalized
`u = (q − min_q)/(max_q − min_q)` is identical between them. So a candidate pair
flips exactly when `−Δlog_prior/Δu` falls between the two `q_scale` values, and
`Δu` can be arbitrarily small on near-tied Q. No readback-time bound can rule
that out, which is why the heuristic was deleted rather than retuned, and why
every arm above is an exact statement about what the C reads.

The measurements that motivated the bound are still true and still useful, just
not as a predicate: at the shipped `CScaleRoot=7 / CVisitRoot=900` the crossing
is byte-identical on the harness position, and lowering `CScaleRoot` to 2.0 or
below makes it observable. Treat that as "this knob is hard to move at the
shipped root scale", not as "this knob is dead".

`tests/test_uci_search_options.py::test_a_no_effect_report_implies_the_search_did_not_move`
pins the implication on the message the operator actually sees, over cells that
**cross** arm boundaries as well as ones that stay inside them — the all-within-arm
cell list is precisely why the original defect passed its own calibration test.

**Two knobs deliberately have no UCI option:**

- `gumbel_scale_after` (and the `*_decay_*` schedule around it) is a **selfplay**
  knob. It lives on `selfplay.SearchConfig` and is applied by
  `selfplay/network_turn.py::_scheduled_gumbel_scale` from the game's move
  number. Nothing in the UCI engine reads it, and a UCI move has no "move
  number in a training game" to schedule against. Use `GumbelScale` for a flat
  match-play noise level.
- `policy_target_temp` is a **training-time** temperature on the policy TARGET.
  It never runs during play. It is not the same knob as `PolicyTemperature`,
  and exposing it would invite exactly that confusion.

### The cost of `PolicyTemperature != 1.0`

`policy_temp != 1.0` disables the compact-legal bf16 leaf transport — the C
bf16 leaf softmax has no temperature hook — so leaves fall back to dense
float32 4672-wide. `mcts/gumbel_c.py` warns once per process when this fires.

The `~1.9x end-to-end` figure in that warning comes from the 2026-08-03
play-path audit (1.63s → 3.12s, 40 searches × 8 boards × 256 sims, CPU).
**It was NOT reproduced when this option shipped, and the attempt is worth
recording because it shows what such a measurement needs.**

A naive `T=1.0` vs `T=1.5` comparison is confounded: a different temperature
searches a different tree, so the two arms do not do the same work. Comparing
`T=1.0` against `T=1.0+1e-7` removes that — numerically identical priors, but
the `!= 1.0` transport gate still trips. Measured that way against a numpy CPU
stand-in evaluator, at the same 40 × 8 × 256 shape: **0.97x, i.e. nothing.**

That 0.97x is a fact about the harness, not evidence against 1.9x. A numpy
stand-in computes the dense policy for every leaf in *both* arms, so the thing
the compact path saves — never materialising or transferring 4672 floats per
leaf — does not exist to be saved. Only an evaluator with the real bf16 legal
transport can price it.

**Update (merge with #379): it has now been priced on a real transport, and
1.9x did not survive.** The 1.9x was measured on the DIRECT evaluator, which
has no bf16 leaf transport to lose in the first place. On the broker path that
distributed selfplay actually runs, the same gate measured **0.87–1.01x,
non-monotone in `T`, inside the instrument's own ±13% noise** — see
`docs/experiment_ledger.md` "selfplay search policy temperature" (e) and the
warning text in `mcts/gumbel_c.py`, which carries both numbers. So treat 1.9x
as an upper bound observed on one transport, not as a cost to budget for, and
**measure on your own transport before paying for it**. The `--policy-temp` and
`PolicyTemperature` help strings say the same thing.

So: treat 1.9x as an unverified upper bound, and **measure on the target
evaluator before running a `PolicyTemperature` sweep at a tournament time
control.** The warning fires once per process, so a match log will tell you the
fallback engaged; what it costs is hardware-specific.

### Setting search parameters in `audit_targets.py`

`scripts/audit_targets.py` scores target candidates against the frozen audit
set. Its search shape is now overridable:

```bash
PYTHONPATH=. python3 scripts/audit_targets.py --checkpoint <ckpt> \
    --gumbel policy_temp=2.2 --gumbel topk=8,halving_div=4 \
    --dump-per-position runs/audit_T2.2.jsonl [--dump-distributions]
```

- Keys are **raw `GumbelConfig` field names**, identical to
  `arena_standard.py --cand-gumbel` / `--ref-gumbel`, so a shape moves between
  the two by copy-paste. The UCI engine CamelCases the same fields
  (`c_scale` → `CScale`); that is the only naming difference in the repo.
- `c_puct` / `cpuct_factor` / `cpuct_base` / `fpu_reduction` are **refused**,
  same as in the arena: inert in a Gumbel search.
- The override applies to the **PLAY row (b)** only. `--gumbel-training-rows`
  extends it to rows (d)/(e); it is off by default because those rows describe
  the target production actually stores.
- **Guarded at the dispatch, not the CLI.** After the `GumbelConfig` is built
  it is asserted field-by-field against what was asked for, and the run aborts
  if anything failed to plumb. This is not theoretical: `_SearchProfile` has a
  fixed field list, so before this guard an override for any field outside it
  (e.g. `halving_div`) would have parsed, printed in the header, and been
  dropped — a flawless null. The realized values are echoed as
  `[audit] b) net + Gumbel search (PLAY settings): --gumbel realized policy_temp=2.2`.

`--dump-per-position` records, per position and per candidate, the chosen move
plus two **paired per-position booleans**: `top1_agree` (chosen move is among
the deep-SF co-best set) and `out_of_top10` (chosen move is outside the deep-SF
top 10, or `null` when the MultiPV list is shorter than 10 and the question
cannot be asked). They are computed once here rather than left to each caller,
because tie handling and short lists are exactly where two reimplementations
would silently disagree. The record also carries `sf_top1` / `sf_top10` (the
reference they were judged against) and the `gumbel_overrides` in force.
`--dump-distributions` adds each candidate's full `{uci: p}` over legal moves.

**Positive control for `policy_temp`** — the knob most likely to be silently
dropped, because 1.0 is a no-op so any plumbing bug looks exactly like "no
effect". Driven through this exact path (32 positions, sims 256, PLAY shape,
`add_noise=False` as the script runs it), against a numpy stand-in evaluator:

| T | ΔH raw prior | ΔH search output | reference (real net, noise ON) |
|---|---|---|---|
| 1.36 | +0.171 | +0.061 | +0.196 |
| 1.50 | +0.210 | +0.087 | +0.266 |
| 2.20 | +0.312 | +0.215 | +0.430 |
| 3.00 | +0.356 | +0.078 | +0.612 |

**Read the prior column first.** It is monotone and unambiguous: the knob
reaches the priors. The search-output column is smaller and *non-monotone* —
it peaks at T=2.2 and falls back at T=3.0 — because the completed-Q transform
re-sharpens whatever prior it is handed, and past some flatness the search
output stops tracking the prior at all. That is the same offsetting effect
already measured in this repo ("163% of the policy gain was the net prior;
search offset it"). So **a small search-output ΔH is not evidence the knob was
dropped**, and a control that looked only at the search output would have
produced a false negative at T=3.0.

Magnitudes here run roughly half the real-net reference: a random-projection
stand-in has a much flatter prior to begin with (H = 3.26 nats over ~30 legal
moves), so the same T moves it less. Re-run on a real checkpoint before
quoting an absolute number.

ΔH ≈ 0 in the **prior** column means the knob is being dropped between the CLI
and the search — find where before reporting any number from that run.

## GPU launch gate

Agent tools and benchmarks that put work on the GPU first call one shared gate
(`chess_anti_engine/utils/gpu_gate.py`; shell launchers call `scripts/gpu_gate.sh`). It exists to
stop **accidental** GPU launches beside a running GPU job: on 2026-11-21 an agent-run launcher
reached the GPU beside a live job twice, and out-of-memory in the live job is the failure that has
happened. **It is not a security control.** It cannot authenticate anyone, and it is meant to be
cheap to pass deliberately and impossible to pass by accident.

**What it checks.** This is the operator GPU check's rule. Every probe fails closed.

- `nvidia-smi --query-gpu=memory.used`: every line is at most the idle ceiling.
  - The ceiling is `idle_mib + 512`, read from `~/chess-artifacts/operations/GPU_IDLE_BASELINE`
    (one token `idle_mib=<MiB>`, at most 4,096) when that file exists.
  - Otherwise it is 3,894 MiB: the largest idle reading banked on this machine (3,382 MiB) plus
    512. The derivation is in the code.
  - A refusal prints the measured value and the ceiling.
  - `--query-compute-apps` is not used. Under WSL2 it does not list another process tree.
- `nvidia-smi --query-gpu=utilization.gpu`: 5 samples one second apart, maximum < 10 %.
- A process scan of your own processes. The caller's ancestors and descendants are excluded, so a
  second copy of the same launcher still refuses. A process counts as busy when:
  - its argv names a GPU entry point (`chess_anti_engine/utils/gpu_entry_points.py`, or any
    `python -m chess_anti_engine.*`). Exemption, for this clause only: its exec environment holds
    exactly `CUDA_VISIBLE_DEVICES=` (empty);
  - it holds the GPU device open (`/dev/dxg` or `/dev/nvidia*`, matched by rdev);
  - its fds cannot be read. A process with an empty command line is still fd-scanned; only a
    zombie (`State: Z`, which holds no fds) is skipped.
- **A launch that has passed holds the device open itself**, from its pass to its end. A tool reads its rows for seconds before torch opens
  the card, and until 2026-12-23 a second launch could pass in that gap unless the tool's name was on the list. Once it holds the device it
  scans the processes again, so two launches that start together cannot both go on. Both may be refused; then start one of them again. A new
  tool now needs no entry. Tools that run from an older checkout do, and so do shell launchers. A listed tool's steps on the CPU must be started with
  `CUDA_VISIBLE_DEVICES=`, or they count as GPU work.

The live run counts as busy. `scripts/train.sh` and everything it starts never call the gate.

**Passes without probing:**

- **Cpu-only.** The tool's own environment holds `CUDA_VISIBLE_DEVICES=` (empty), or the
  resolved device is exactly `cpu`. Any other device string (`0`, `gpu`, `mps`, `auto`, `cuda:1`)
  is probed.
- **No-gpu.** The host has neither a GPU device node nor `nvidia-smi`.
- **Inherited.** A child of a launcher that already passed. The parent exports
  `CAE_GPU_GATE_PASSED=<pid>:<tool>`, and the child verifies through `/proc` that the pid is a
  strict ancestor other than init. A marker naming pid 1 or the child's own pid is ignored, and
  `--for-pid` refuses both. A launcher that starts K GPU processes therefore gates once, and the
  children do not refuse each other. When the parent passed by override, the marker is
  `<pid>:<tool>:allowed`, and each child prints the loud override line too. A shared pass (below) leaves
  `<pid>:<tool>:shared`: a child's note repeats it, and a child that states no need of its own is checked anew instead.

**Several nets of one experiment train at the same time** with `scripts/side_by_side.py`. A trainer waits for its own Python thread
most of the time and leaves the card idle. The program is the one owner that passes the gate; each net trains in a child of its own,
with the tool and the arguments that it would have alone:

```bash
$PY -IBu scripts/side_by_side.py --net k_1=7000 --net e6_1=9000 -- <tool.py> train --arm {net} --device cuda ...
```

- The number is the most GPU memory (MiB) that torch may reserve for that net. The run does not start unless the card has room for all
  limits, 1,024 MiB a process for the CUDA context, and 2,048 MiB that stay free (`--reserve-mib`).
- It needs a plain `OK` of the gate for itself. A forced, shared or inherited pass starts nothing, and there is no `--allow-busy-gpu`.
- A net that fails does not stop the others (exit code 1 at the end); STOP or HOLD of the tool gives 9. TERM ends all of them. No trainer
  outlives the program.
- **The tool's nets must not write to a common file.** Setup before it and scoring after it stay steps of their own.
- Two runs still never share the card. [Its record](experiments/2026-12-23-nets-side-by-side.md) shows three nets at once: the same bits as alone, in
  2.18 times less time. Four at once are not shown, nor are nets of more than 16M numbers.
- **Hold every other run while it is used.** The program holds the GPU device from its pass on, so every gate refuses beside it, also an older
  one that does not know its name; but a refused launch stops the run that made it.
- With `--device cpu` the program starts itself once more with the card hidden, so that no gate takes it for GPU work.

**`--cuda-graphs`** of the scratch loop launches each training pass as one recorded CUDA graph instead of about 1,800 kernels
(`train/pass_graph.py`). It is off by default and is not adopted for test runs either. [Its record](experiments/2026-12-23-recorded-training-pass.md)
reads CORRECT, BUT TOO LITTLE GAIN twice. The bits on the card are the same, but too little time is saved: 2.19 times as many updates a second for the
main line's net alone and 1.49 for a small net with links; with three nets at once, whole windows took 1.47 and 1.02 times less time in two pairs.
The train summary's `cuda_graphs` counts the updates that were replayed; the first of a window and its short last batch run plainly. After a resume it
counts the whole window, with one more recording of the average.
A run's configuration pins it, so a resume can turn it on only with `--allow-config-change`.

**Several generations of a line may share one pass of the gate**, a block (`scripts/run_block.py`). It is off: only a run whose table has the group
`block` (`scripts/runs/__init__.py`) makes them. [Its record](experiments/2026-12-24-generations-in-blocks.md) says what was shown.

- The supervisor starts `scripts/rl_run_block.py`, the conductor. It passes the gate, holds the GPU device open and no memory on it, and starts today's
  jobs one after the other. Every generation keeps its own request, log, record, seal and receipt, and is checked before the next one starts.
- **Before each further job the conductor looks at the card again**: the memory in use against the idle ceiling, and who holds the device
  (`gpu_gate.still_alone`). It does not sample the utilisation. If the card is not its own any more, the block is over, and the next
  generation asks the gate, which refuses or shares as ever. After a shared pass every generation asks the gate anew. A single query by the system's own
  `nvidia-smi` does not end a block. One that repeats itself (`-l`, `dmon`) does, and so does any other program that holds the device.
  A process whose open files cannot be read gets three seconds. It does not end the block when it has ended by then or the kernel is still ending it; when it
  lives and stays unreadable, it does.
- **Between two generations of a block the card is not free**, as it is for some seconds without one: the gate of any other program refuses. To let one in,
  put the run's HOLD beside it. The generation that plays goes on to its end, the conductor ends with it, and nothing new starts.
- A block that is over, for whatever reason, needs nothing: the supervisor begins the next one.
- **A table can let the card rest between two generations** (`block.rest_s`, 1 to 60 seconds, off; [its record](experiments/2027-01-01-rest-in-the-block.md)), and let the trainer wait longer than
  the players (`block.trainer_later_s`). The `lever` of each generation's `health` line then says how long after the last work the trainer and the players began. One that began earlier than
  asked rejects the generation. A HOLD that comes before the next players have begun then frees the card up to 45 s later than without a rest.

**Sharing the card with foreign jobs** is off. It takes the launcher's own request and the owner's leave:

- **The launcher asks for it at its call and states the free GPU memory it needs.** Five do:

  | launcher | asks | needs |
  | --- | --- | --- |
  | `rl_vp_phase.py`, the child of run VP's code | always, but not with `--own-gpu` | 26,025 MiB |
  | `rl_run_phase.py`, the child of a run with a table (`scripts/runs`) | always, but not with `--own-gpu` | what its start record holds: the most that the collect's own check demands of a line, and 4,096 MiB |
  | `rl_run_block.py`, which starts such children in blocks (above) | always, but not with `--own-gpu` | the same |
  | `bt4_node_odds_match.py`, the games runner, against Stockfish only, with at most 4,096 evaluator rows | with `--share-gpu`, which the `argv` of `vp_panel.py` and `unit_link.py` adds | 12,440 MiB |
  | `early_nets.py play`, our net against early Lc0 nets and a published one, at a fixed number of searches | always | 10,240 MiB, never measured; each of its at most four processes may take 1,536 MiB and fails above that |

  Every other launcher is refused as above, whatever the file holds: the timing tools, games on a clock, the games runner
  against an engine with a net, the older loops and their supervisors. `tests/test_gpu_gate_coverage.py` lists the five.
- **The file `~/chess-artifacts/operations/GPU_SHARING_ALLOWED` gives the date and names the folders that the foreign jobs run
  from.** For example:

  ```
  2026-12-21 min_free_mib=26025
  foreign=/data/physics
  foreign=/opt/venvs/physics
  ```

  - The first line is a date, at most 14 days old. `min_free_mib=<MiB>` after it is optional. It raises the need of all
    five launchers and never lowers it.
  - Every further line names one folder, and there must be at least one. A folder is absolute, written out in full (no `~`,
    no wildcard, no `/` at the end) and exists. These are refused: a folder of the whole system or of a user (`/`, `/tmp`, `/home`,
    a home folder, a mount point, anything in `/usr`, `/var` and the like), a hidden folder of the home folder, and every
    folder that holds a checkout of this repository, `~/chess-artifacts` or an environment with our package, or lies in one.
    The gate looks for our package in the folder and one level below. An engine or a GPU environment of ours that does not hold it
    shows nothing: do not name a folder that holds one.
  - Name the folder that the jobs are started in, or their Python environment. A job that uses both matches with either.
  - Any fault in the file, in any line, switches sharing off, and the gate says which.

A launch that asks and would be refused then passes with `OK shared` when

- no GPU job of this repository runs, by the same argv clause as above;
- every process that holds the device is foreign, and the gate names it. Foreign takes both: its working folder or a file it
  has loaded lies in a named folder, and nothing shows that it is ours. It is ours when its command line, folder, executable,
  `PYTHONPATH`, `VIRTUAL_ENV` or any file it has loaded lies in a checkout, under `~/chess-artifacts` or in an environment that holds
  our package, when its environment holds a `CAE_*` variable, or when one of our jobs is among its ancestors. **Every other process
  counts as ours**, one whose fds cannot be read with them. The refusal says why, and with it the process's working folder;
- the free GPU memory covers the need. Utilisation is reported and does not refuse.

What to know about it:

- **It cannot tell a process that uses the card from one that only holds the device open**, as a CPU-only JAX job does. The host
  shows memory and utilisation for the whole card only. A shared pass therefore says whether the whole card was idle at that
  moment (`card_idle`), and no more.
- **A game on the desktop is not recognised while a foreign job holds the device.** Without one, memory in use above the idle
  ceiling refuses, because nobody on this host can be named for it. With one, the free memory alone decides.
- **The gate looks once, at the start.** When a foreign job takes the memory later, run VP's supervisor pauses (exit 75) if the
  child started on a shared card and its log holds torch's out-of-memory error or the collect's own refusal. That is no counted
  failure, and the resume plays the generation again. The run prints how often it happened to that job. After the third
  time the child starts with `--own-gpu`: it does not ask to share, so it waits until nobody holds the card, and when it runs out of
  memory there, that counts as its own failure. A cell of the panel ends unsealed and is played again.
- **Where the needs come from.** 26,025 MiB is the 21,929 that the collect's own check demands before it plays (`check_vram`,
  four processes at 200 searches; six at 100 need 21,732 by the same fit), and 4,096 to spare. A collect that is given its
  net asks for less where its very shape was measured: 9,576 for six players with the compiled forward
  (`collect.compiled_players`). The supervisor does not name the net and keeps to the fit. The only measured peak of four
  processes at 200 searches is much lower: 8.6 GiB on the whole card, 3.3 of it in use before
  ([VN's record](experiments/2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md)). The games against Stockfish were
  never measured. 12,440 MiB is the 8,344 at which two larger nets peaked in the arena with the same evaluator, desktop included,
  and 4,096 to spare.
- **What says that a job shared the card:** a generation's log, its job record and the end seal's job list; a panel cell's
  `settings_<label>.json` (`gpu`: what the gate saw). Neither has such a field when it had the card to itself.

**The override** is the per-invocation flag `--allow-busy-gpu "<reason>"`. The reason is required
and non-empty, and the gate prints one loud stderr line with the reason and what it saw. Wrappers
that cannot pass flags use the environment twin `CAE_ALLOW_BUSY_GPU="<reason>"`. Use it for:

- the owner's engine checks beside training ("GPU use OK for engine checks");
- arenas inside an operator pause window.

**Agents may not pass it.** That is a rule in their briefs, not a mechanism.

Exit codes: 0 pass, 8 refused (with the reason), 2 usage error (an empty reason). In a shell
launcher, before the first GPU child:

```bash
_gate=$(bash scripts/gpu_gate.sh --tool NAME --for-pid $$ ${ALLOW_BUSY[@]+"${ALLOW_BUSY[@]}"}) || exit $?
[ -z "$_gate" ] || export "$_gate"
```

**The most likely benign refusal** is a process of yours holding `/dev/dxg` while doing no GPU
work: a CPU-only pytest that imported torch without `CUDA_VISIBLE_DEVICES=` (empty), or an
`nvidia-smi -l` / `nvtop` monitor. The refusal names the pid and its command line. Stop that process,
or run your CPU work with `CUDA_VISIBLE_DEVICES=` (empty).

**Experiment banks and other launchers that run their own guard** should hand the pass on, so their
gated children (arenas, `lc0_control_train.py`) do not refuse the parent's own GPU memory. Right
after the bank's own guard passes:

```bash
export CAE_GPU_GATE_PASSED=$$:<bank-name>
```

The variable must name the bank's own shell (`$$`), so the children can verify it as an ancestor.

Gated today:

- `arena_standard.py`;
- `match_vs_uci.py`: the harness only, never the engine (`chess_anti_engine.uci` / `deepfin`);
- `match_checkpoints.py`, `match_vs_handicapped_sf.py`, `lc0_control_train.py`;
- `bench_uci_engine.py`, `uci_prewarm.py`, `tcec_autotune.sh`;
- the HIGH `bench_*` / `profile_*` tools, `bench_batch_wait.sh`;
- `train_bootstrap.py`, `e2e_strength_test.py`;
- `factorial_prepare_and_train.py`: at startup, and again right before training A, with a bounded
  900 s wait;
- `python -m chess_anti_engine.arena`, `build_aot_packages.py`, `validate_time_mgmt.py`;
- `simple_rl_loop.py run`. It gates once at start, then trains in-process, and its arena child
  inherits the pass. Its single-stage subcommands (`collect`, `train`, `evaluate`) are not gated:
  owners drive them under their own guards.

Every other GPU script is named, with a reason, in `tests/gpu_gate_ungated.py`: live-run
infrastructure, owner-run research launchers, pinned launchers, and MEDIUM agent tools. Ungated
parents that start gated children:

- `bt4_confirmation.py`, `bt4_direct_screen.py`, `bt4_one_epoch_screen.py`,
  `combined_corpus_train.py`. Checked: the parent imports no torch and runs one child at a time from
  its pinned runtime, so a gated child does not see a busy parent.

`tests/test_gpu_gate_coverage.py` keeps this list, and the entry-point list, true to the code.

## Moving RL work to a new Torch/CUDA stack

The live and RL runtimes use the shared `.venv`: CPython 3.10 with torch 2.10.0+cu128. That venv
is not built from `uv.lock`. It lacks `zstandard` and `msgspec`, so it cannot be recreated from
the repository. Never change it in place.

No CI job runs torch 2.10. CI's test, lint and records jobs run CPython 3.13 with torch
2.14.0+cpu from the lock. `join-race-py310` runs CPython 3.10 from
`.github/join-race-py310-requirements.txt`, also with torch 2.14.0+cpu, and only for the join
tests plus two `match_vs_uci` timeout tests (`scripts/validate.py join-race`).

The candidate stack is the lock's `cu130` profile (torch 2.14.0+cu130), synced into a new
directory. Avoid the CUDA 13.2 and 13.4 wheels. The 2026-11-24 Codex probes on this WSL driver
(621.01, UMD 13.5) recorded aborts in `cudaGetDeviceCount` with `free(): invalid pointer`:
- CUDA 13.2 aborted in a C probe that loads only `libcudart`, with no Python involved. CUDA 13.0
  passed the same probe. Receipt: `task-13/deepfin-nov24-next/torch-new-search-preflight/native-cudart-trace/run-readback.json`,
  sha256 `9b66e020…4bca4d26`.
- CUDA 13.4 aborted in the Python ctypes probes. Receipt: `cu134-runtime-probe-readback.json`
  in the same directory, sha256 `b9f04613…ec65e77`.

The directory is the Codex handoff folder `Documents/Codex/2026-10-02/` in the Windows user
profile.

Run these steps on a free GPU, cheapest first, and stop at the first failure.

**No tolerance is fixed in advance.** Each step's pass limit is derived in the same session from
an old-vs-old repeat on the same inputs. `scripts/stack_equivalence.py judge --repeat
<old-vs-old.json> --candidate <new-vs-old.json> --multiple 3` passes only when every
disagreement figure is at most 3× the repeat's. The 3× is a proposed default for the owner, not
yet decided, like the cut-over rule below. A repeat figure of exactly 0 cannot be scaled: the
judge returns `DEGENERATE_REPEAT` (exit 3). Deterministic kernels give this on a repeat run with
identical shapes. When that happens, rerun the repeat with a kernel-shape perturbation (each step
names it) and judge against that run. A figure that fails outranks a degenerate one (exit 1).
The judge refuses (exit 2) inputs it cannot compare: the same readout passed as both files, no
figures, unequal figure sets, different rows or row selections, or unknown `--figures` names.

1. **Setup (CPU).**
   - Sync the candidate: `UV_PROJECT_ENVIRONMENT=<new venv> uv sync --locked --extra dev
     --extra cu130 --no-install-project`.
   - In one detached worktree at the pin, run `build_production_extensions.py` once with each
     interpreter. The `cpython-310` and `cpython-313` builds sit side by side.
   - Check that `PYTHONPATH=. <py> -c "import chess_anti_engine;
     print(chess_anti_engine.__file__)"` prints the worktree for both interpreters. An editable
     install in an older venv can point at another checkout.
2. **fp32 forward.**
   - Run `scripts/rl_audit_score.py forward --device cuda` with the SL base on the rl-audit rows,
     each time into a new `--out`: old at `--batch 64`, old at `--batch 64` again, and new at
     `--batch 64`.
   - Read each pair with `stack_equivalence.py forward A B --rows <rows> --mask
     <leak_mask.npz>:leak --mask-invert`, then judge new-vs-old against old-vs-old.
   - Perturbation if degenerate: old at `--batch 48`.
3. **Production precision (bf16 CUDA-graph collect evaluator) and search.**
   - Run the same short `simple_rl_loop.py collect` three times: old, old again, new. Use the
     same openings, seed and flags, 64 sims and `--full-prob 1.0`.
   - Read each pair with `stack_equivalence.py search <collect A> <collect B>`. It joins the
     first fresh root of every game on `(opening_id, ply_index, x_hash)`. Then judge.
   - Perturbation if degenerate: repeat the old run with a different `--concurrency`. This changes
     the batch shapes, and may also change which game gets which noise. In that case judge only
     the net-output figures against it: `judge ... --figures log_prior_max_abs,wdl_max_abs`.
4. **Throughput, in old/new/new/old order.**
   - Collect games/h at the fast-volume B8 bench settings
     ([record](experiments/2026-11-29-rl-fast-volume-proof.md), Stage 0), changing only the
     interpreter.
   - The trainer's `window_timing` s/update on one banked pool.
   - Compiled UCI search nodes/s, with its per-stage breakdown: `scripts/search_stage_timing.py`
     (next section).
5. **Three-update memory smoke.**
   - Use the banked
     `~/chess-artifacts/operations/rl-run1-volume/prelaunch/train_mem_smoke.py`, sha256
     `2ce38774…2d5c54`. It produced the banked 16.96 GiB reading, and its kC flags (the `argv` in
     that run's `smoke_mem.json`) still parse on main under both interpreters.
   - Run the same file under each interpreter. The repository has no copy, and the banks hold
     several divergent ones; name the file by sha256.
   - Pass: peak reserved ≤ 0.85 × the device's memory, ≤ 1.1 × the old stack's peak in the same
     session, and flat from update 2 to 3.
6. **Self-match screen.** Play 400 games with `scripts/match_vs_uci.py`: the same net and nodes,
   one engine per interpreter, separate compile caches. Pass: score within 0.45–0.55. This is a
   screen, not evidence of strength.

**Proposed cut-over rule (for the owner; not yet decided).** His standing instruction is "faster
and 5090-safe". As a reading of that, cut over only if all of these hold:
- games/h is up at least 5 %, with each new arm faster than each old arm;
- trainer s/update is no more than 2 % worse;
- steps 2, 3, 5 and 6 pass.

Faster UCI startup does not count, because the collect path does not use `torch.compile`.

Every arm and control of one experiment trains and plays on one stack, and the record names that
stack. To compare data across stacks, use the decoded `content_digest` from
`scripts/simple_rl_collect_gates.py`, not `sha256_tree` lineage digests. Between the shared venv
(zarr 2.18.3, numcodecs 0.13.1) and the lock (zarr 2.18.7, numcodecs 0.15.1), about 10 % of
compressed chunk files differ in bytes, while the decoded arrays are bit-identical.

## What blocks the cut-over, and how to measure it

The owner wants the newer stack (2026-12-01). The only recorded reason against it is search
speed. Codex's warm old/new/new/old pair (2026-11-24, `FABLE-HANDOFF-20261125-0402Z.md` in the
Codex `task-13/deepfin-nov24-next/` folder) ran the compiled UCI engine at max-autotune, three
positions at 20,000 nodes:

| Stack | Warm readiness | Steady search |
|---|---:|---:|
| CPython 3.10, torch 2.10.0+cu128, Triton 3.6 | 60.1 s | 13,419 nodes/s |
| CPython 3.13, torch 2.14.1+cu130, Triton 3.8 | 37.9 s | 12,553 nodes/s (−6.45 %) |

What the receipts fix:
- **Geometry.** The two traces made the same calls: 208 calls / 57,062 rows (old) and 207 /
  57,202 (new) over the three searches (`PROFILE-RECEIPT.md`). That is about 21.5 ms against
  23.1 ms per evaluator call, a gap of about 1.6 ms per call.
- **GPU busy share.** GPU busy was 70–74 % during search (new stack only, about 1 Hz samples,
  `cu130-baseline/PHASE-UTILIZATION.md`). So the CPU side is about a quarter of the wall time.
- **Caches.** Each stack ran from a different compile-cache seed: old from an earlier
  measurement, new from its own cold run.
- **Spread.** No within-stack spread was reported.
- **Not measured.** Codex's per-call profiler patch (`b74-uci-async-profile.patch`) was never
  run.

`scripts/search_stage_timing.py` measures the split. Its `run` subcommand:
- starts the real engine with the interpreter that runs the script, passing every engine flag
  through `--engine-arg`;
- wraps the one evaluator object the search calls, and changes nothing else;
- banks every evaluator call raw (`calls.jsonl`), in four stages:
  - `between`: C backup, the C tree walk that writes encoded leaves into the pinned buffer, and
    the search loop's Python;
  - `call`: the dispatcher chain's Python, the owner-thread hop, and the H2D/graph launch;
  - `overlap`: from the call's return to the start of its wait. A pipelined search (two slots,
    `gumbel_c.py`, only with `n_boards >= 64` and no persistent tree) walks the C tree for the
    other group here while the GPU works, so a slower walk shows up in this stage. The UCI
    single-game search does not pipeline, so this stage should stay near zero there;
  - `wait`: the GPU tail.
- reports each search's `residual`: its wall time minus the sum of all four stages. That covers
  the time before the first call and after the last one, plus UCI overhead.
- measures only the UCI defaults that the stage model is valid for: it refuses an `--engine-arg`
  of `--walkers` other than 1 or `--eval-cache-entries` other than 0.
- marks the run INVALID and exits non-zero, keeping `summary.json` and `calls.jsonl`, when any of
  these hold:
  - a search's stages sum to more than its wall time;
  - a search called the evaluator from more than one thread;
  - the unexplained residual is above `--max-residual-share` (default 10 % of the timed wall);
  - a search ended on an evaluator other than the wrapper (a rebuild or health re-check);
  - the wrapper's call count after warm-up differs from the evaluator's own forward count
    (its `shape_ledger`);
  - the engine's check file (`calls.jsonl.check.json`) is missing, unreadable or incomplete.

  The forward-count equality has so far been verified on CPU only. The first CUDA run prints both
  counts (`forward_count_check`) and must show them equal.

  `compare` refuses invalid runs.
- with `--kernel-profile-calls A:B`, runs `torch.profiler` inside the same engine over calls A..B
  after the engine's own warm-up. It banks per-kernel device time and the HtoD / DtoH / compute
  split at the realized shapes. Searches containing a profiled call are left out of the timing.

Calls 40:60 normally fall inside the untimed `--warmup` search. A timed search that contains
them is left out. A window longer than its search closes at the end of that search, because each
`go` runs on a new thread and the profiler can only stop on its own; `kernels.json` then records
`ended: search_boundary` and the calls actually profiled. CUDA activity is profiled only when the
engine runs on CUDA; a `--device cpu` run never initialises CUDA (`engine_cuda_initialized` in
`summary.json`).

`compare` takes four run directories (old/new/new/old). For each stage it reports the gap between
stacks against the spread within each stack, and with kernel profiles, the per-kernel differences
per call. `env` prints the stack settings; `run` also banks them from inside the engine.

### Ranked hypotheses for the 6.45 %

Ranks 1–4 are priors from the code and the receipts, not measurements. Ranks 5–8 are already
checked on CPU or in the receipts.

0. **The gap is noise.** It rests on one pair per stack with no spread. Confirm with step 1
   below: the gap must exceed the within-stack spread.
1. **Forward compute is slower on the GPU.** The forward is about three quarters of each call.
   Candidates:
   - Triton 3.6 → 3.8 codegen and inductor 2.10 → 2.14 fusion choices;
   - cuBLAS 12.8.4 → 13.1.1 GEMM kernels;
   - the mem-efficient SDPA kernel, which the smolgen float mask selects over flash, built with
     nvcc 12.8 against 13.0;
   - a change in an autocast op list.

   Confirm: the `compute` split per call differs by about the call gap. In
   `kernels.largest_differences_us_per_call`, the kernel family names the cause: `triton_*`
   (codegen/fusion), GEMM names (cuBLAS or `triton_tem_*` templates), `fmha*` (SDPA), or a dtype
   change in a name (autocast). `kernel_launches_per_call` also changes when fusion did.
2. **Autotune selection and cache state, not the stack.** Max-autotune plus
   `coordinate_descent_tuning` benchmark candidate kernels at compile time and cache the winners,
   and the two arms used different seeds. Confirm in step 1, where every run compiles into its
   own empty cache: if the within-stack spread reaches the gap, the pair measured caches. Then
   repeat with `--engine-arg=--compile-mode --engine-arg=reduce-overhead`, which does no
   autotune. If the gap disappears there, the cause is autotune choice.
3. **The CUDA-only launch path costs more.** This is dynamo guard evaluation, cudagraph-tree
   replay bookkeeping (Python in inductor, changed between the versions), and fp32 input staging.
   Confirm: the `call` gap is resolved in step 2.
4. **Host↔device copies.** cudart moves from 12.8 to 13.0 on the WSL2 `dxg` path. The input is
   fp32, because `CAE_UCI_COMPACT_BF16` is off by default: 175 planes × 64 × 4 B = 44.8 KB per
   row, about 17 MB per 384-row bucket. Confirm: the `htod` / `dtoh` split per call.
5. **Python 3.13 in the per-call glue.** Checked on CPU on 2026-12-01: old/new/new/old with
   `--stub-forward`, a tiny model, eager, 20,000 nodes × 3 positions × 3, on a host at load
   18–22:
   - `between` per call: 5,981 / 6,598 µs (old) against 6,036 / 6,401 µs (new). Gap −71 µs,
     within-stack spread 617 µs.
   - `call` per call: gap −81 µs, spread 299 µs.
   - The owner-thread hop (`hop`, 20,000 calls) is faster on 3.13: about 98 µs against 115 µs
     mean.
   - A rerun with the overlap/residual accounting, pinned to one shared core at load 28
     (everything about 2× slower and noisier), was also unresolved: `between` gap +1.1 ms
     inside a 2.2 ms spread, `call` gap 0.0 ms inside 1.5 ms. `overlap` was 0 (no pipeline) and
     the residual was 3 % of the wall.

   A 1.6 ms per-call loss on the CPU side would be a 25 % slowdown of that side, so this is
   excluded at CPU. On the GPU, the `between` and `overlap` gaps in step 2 recheck it on the
   production tree.
6. **More or smaller calls.** Excluded by the receipt's call and row counts. Each run's
   `rows_per_call` and `bucket_rows_histogram` recheck it.
7. **Changed backend-flag defaults.** Excluded: `search_stage_timing.py env` on both venvs
   (2026-12-01) gives identical values for:
   - every `torch.backends` flag the repo relies on implicitly: matmul TF32 off, because the UCI
     path never sets it (`run.py` and `worker.py` do); cuDNN TF32 on; bf16 reduced-precision
     reduction on; `float32_matmul_precision` "highest"; `cudnn.benchmark` off;
   - SDPA: flash, mem-efficient, math and cuDNN all enabled, in the same priority order;
   - cuBLAS as the preferred BLAS;
   - the inductor and dynamo config keys, and the mode presets (`max-autotune` =
     `max_autotune` + `coordinate_descent_tuning` + `triton.cudagraphs` on both).

   Only versions differ: CUDA runtime 12.8.90 → 13.0.96, cuBLAS 12.8.4.1 → 13.1.1.3, cuDNN
   9.10.2 → 9.24.0, Triton 3.6.0 → 3.8.0, NCCL. torch 2.14.0 (lock) and 2.14.1 (the measured
   venv) differ in nothing else. Flags the engine sets at run time on CUDA are in each run's
   `calls.jsonl.env.json`.
8. **Not candidates for this gap:**
   - AOT packages: the UCI engine compiles JIT, and AOTInductor is a broker-only path;
   - channels-last: nothing in the repo uses it, and the net is a 64-token transformer;
   - the allocator: cudagraph trees replay from a private pool captured at warm-up, and the UCI
     path sets no `PYTORCH_CUDA_ALLOC_CONF`.

   A kernel table with grown layout-conversion kernels would reopen the second.

### Commands

Run in one worktree at the pin, with the C extensions built for both interpreters (protocol
step 1), on a free GPU. `run` goes through the GPU launch gate. Each run gets a new directory
under `~/chess-artifacts/`.

```bash
OLD=~/projects/chess/.venv/bin/python                       # never modified
NEW=<candidate venv>/bin/python                             # protocol step 1
CK=<checkpoint>; R=~/chess-artifacts/torch_cutover/stage_timing_<date>
# Step 1 (H0, H2): nps only, each run compiling into its own empty cache.
for i in 1 2 3 4; do PY=$OLD; [ $i = 2 ] || [ $i = 3 ] && PY=$NEW
  PYTHONPATH=. $PY scripts/search_stage_timing.py run --checkpoint $CK --device cuda \
    --out $R/nps$i --label nps$i --no-trace \
    --engine-arg=--compile-cache-dir --engine-arg=$R/cache$i; done
PYTHONPATH=. $OLD scripts/search_stage_timing.py compare $R/nps1 $R/nps2 $R/nps3 $R/nps4
# Step 2 (H1, H3, H4, H5): traced, reusing step 1's caches, kernel profile in the warm-up search.
for i in 1 2 3 4; do PY=$OLD; [ $i = 2 ] || [ $i = 3 ] && PY=$NEW
  PYTHONPATH=. $PY scripts/search_stage_timing.py run --checkpoint $CK --device cuda \
    --out $R/stage$i --label stage$i --kernel-profile-calls 40:60 \
    --engine-arg=--compile-cache-dir --engine-arg=$R/cache$i; done
PYTHONPATH=. $OLD scripts/search_stage_timing.py compare $R/stage1 $R/stage2 $R/stage3 $R/stage4
```

Read step 1 first. Stop if `nps_wall` is not resolved.

In step 2, read every row of `compare`: the four stages, `residual_per_call` and
`wall_per_call`. A verdict needs `residual_per_call` near zero and its gap unresolved. Otherwise
time is going somewhere the stages do not see, and no stage can be named. Given that, the blocker
is the resolved stage gaps that add up to about the `wall_per_call` gap (about 1.6 ms per call).
A smaller `wait` together with a larger `overlap` or `between` means the CPU side got slower,
not the GPU faster.

The wrapper's own cost is the step-1 vs step-2 `nps_wall` difference on the same cache. A fix
lands as its own change, and the throughput step of the protocol above is rerun on it.

## Static analysis

Choose validation scope using [development guidance](development.md#validation-by-change-scope).
Documentation-only work does not require the code lint gate.

`./scripts/lint.sh <paths>` — default gate is ruff + basedpyright + vulture, a few
seconds, kept at **zero findings repo-wide with no baseline**. CI gates basedpyright on
the whole repo.

```bash
./scripts/lint.sh                    # ruff + basedpyright at CI's scope — final code validation
./scripts/lint.sh --changed          # changed/untracked .py (basedpyright: whole repo)
./scripts/lint.sh --deep [paths...]  # + skylos + ruff cleanup report (advisory, ~40s)
```

**Naming paths is the only thing that narrows basedpyright** — 2 files analyzed in ~1.4s
versus 544 in ~32s whole-repo. Every invocation without paths (bare, `--changed`,
`--fast`, `--deep`, `--slop`, `--all`) runs it at `pyrightconfig.json`'s whole-repo scope,
which is what CI runs. A path-scoped run cannot see breakage the change caused in a file
it never opened; that is how PR #295 turned `main` red. For code changes, run the
no-argument form on the final candidate as described in the development guidance.

`--changed` narrows **ruff and vulture** to the changed `.py` files, falling back to the
full default list when the change collected none. It is a scope *swap* for basedpyright,
not purely a widening: a changed `.py` outside `pyrightconfig.json`'s include set is no
longer type-checked by it. `setup.py` was the only tracked file in that position and is
now in the include set, so there is no in-tree instance left — but a new top-level `.py`
would need adding there too.

In a **fresh worktree the whole-repo form is not clean until the C extensions are
built**: without the three in-place `.so` files it emits 120 spurious
`reportMissingModuleSource` errors (`chess_anti_engine.encoding._lc0_ext`,
`chess_anti_engine.mcts._mcts_tree`, `chess_anti_engine.encoding._features_ext`), which
all disappear after `python3 scripts/build_production_extensions.py`.

`--deep` sweeps the not-yet-gated ruff groups (B, NPY) as a cleanup shopping list; only
the needs-judgment tail remains there (B905 `zip strict=`, B008 call-in-default, NPY002
legacy-RNG — never autofix, NPY002 changes RNG streams). Promote a rule into the
`pyproject.toml` gate once it reaches zero findings.

Config lives in `pyproject.toml` (`[tool.ruff.lint]`, `[tool.vulture]`) and
`pyrightconfig.json` (rules we'll never fix are disabled outright — ML-typing noise like
`reportAny`, `reportMissingTypeArgument`).

Lint tool versions are exact-pinned in the dev extras so local and CI agree; the weekly
`lint-canary` workflow runs latest tools non-blocking to surface upcoming breakage. To
bump: upgrade local, run the gate, commit new pins.
