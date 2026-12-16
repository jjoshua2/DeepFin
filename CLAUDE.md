# Project guidance

Shared guidance for every agent. `AGENTS.md` points here; keep one copy.
This guide holds durable project constraints. Task-specific procedures live in
Skills and the linked documentation. Explicit user direction sets the task scope;
historical plans and experiment entries are evidence, not new assignments.
When documentation disagrees with the running system, check the relevant source,
config and artifacts, and describe the discrepancy.

## Purpose and navigation

This project trains chess networks primarily against Stockfish, including research
into its blind spots. The distributed loop is selfplay → shard upload → disk-backed
replay → training → checkpoint → model publication to workers.

- [Development](docs/development.md): setup, commands, validation and code map.
- [Toolchains](docs/toolchains.md): corpus, offline training, match and agent entry points.
- [Branch lifecycle](docs/branch_lifecycle.md): main owns development; live pins deployment.
- [Experiment records](docs/experiments/README.md): preregistrations, readouts and prior evidence.
- [Evaluation](docs/eval_protocol.md): decide what a measurement can establish.
- [Model heads](docs/model_heads.md): head/target/loss semantics; read before changing them.
- [Operations](docs/operations.md): training, pause/recovery, config reload and deployment.
- [Loop audit](docs/rl_loop_audit.md): measurement traps and stage invariants; read the
  relevant method and stage sections when diagnosing the pipeline.

`configs/pbt2_small.yaml` is the production configuration template;
`configs/default.yaml` is a reference model. The live checkout can differ from
`main`, and a checkpoint carries its own architecture. Read the relevant config or
checkpoint rather than copying sizes, paths or tuning values from prose.
Research configs and dated plans do not establish what is currently enabled.

## Preserve running work

Put reusable tools and fixes on `main`. The live branch may lag main for an experiment;
it is not a separate development line. If an urgent fix is first made live, open its
main-targeted PR in the same session and link it in the run record. Deployment of a
main revision remains a separate, intentional operation.

This machine often has long-running training, generation and monitoring jobs.
Before an action that affects them, identify the owning checkout, process, config,
artifacts and resource use. Continue from existing records and banked data before
starting replacement work. Preserve unrelated dirty files and detached jobs.

Use a separate worktree for branch work when a checkout serves a live run. Never
switch or reset that checkout underneath it: the live YAML is re-read during training.
A merged PR does not update Python already loaded by a process or its native extension
image. Plan adoption and any restart separately from merging.

Group new manual worktrees under `~/projects/chess-worktrees/<task>` on
this host, or use the agent tool's dedicated worktree directory outside checkouts.
Keep temporary and frozen runtime worktrees distinct; do not move running runtimes.

Give independent code-writing agents separate worktrees; read-only reviewers can
share a checkout. Shared artifact inputs are read-only, and each run gets a distinct
output directory so code isolation does not hide collisions in shared storage.

Keep development and agent workspaces code-only so they can be copied freely.
Datasets, labels, weights, checkpoints, caches and run output use explicit shared
paths outside every checkout, including the source workspace. Preserve existing live artifact paths until their readers and queued
jobs have migrated; see [workspace storage](docs/workspace_storage.md).

A live YAML edit is a production change. Trace schema → validation → consumer →
reload behavior for the affected key; acceptance does not prove it takes effect.
Validate a copy first and verify the realized value after adoption. Some keys are
restart-only, and removing an override may leave the old value in memory. The live
run Skill and operations document cover the mechanics.

A bad live value fails in one of three ways, (a)-(c), which code comments cite by
letter; (d) is a former fourth that now only warns:

- **(a) Rejected by the loader**: a key not in the schema (`utils/config_yaml.py`), or
  a value failing a check in `flatten_run_config_defaults` (strict booleans,
  `pb2_bounds_*` shape, flag pairings, the `lr`/`pb2_bounds_lr` checks, the range
  checks on `exploit_replay_share_fraction` and the PID node bounds; read the function). Mid-run the whole reload is rejected and the old config kept, so other
  edits in the same save are not applied; at launch it is fatal. Before a restart,
  compare the live YAML's keys with the target revision's schema.
- **(b) In the schema, rejected by a validator that runs inside the iteration loop**
  (chiefly `TrialConfig.from_dict`): the reload succeeds, the validator raises and
  the trial dies.
- **(c) In the schema but not range-checked**: applied raw and silently. `lr`: the
  loader rejects a non-numeric, non-finite, boolean or negative value (class (a)).
  Where `pb2_bounds_lr` is set (production) a valid YAML `lr` is silently not applied,
  at launch or mid-run: the LR comes from the bounds, and from `experiment_state` on
  resume, so change those. Without `pb2_bounds_lr`, YAML `lr` is applied raw (LR
  above 0.003 has destroyed the model).
- **(d) A retired key** (`RETIRED_CONFIG_KEYS` in `config_keys.py`: out of the schema,
  read by no production path): not a failure. The loader drops it with a warning at
  launch and on each live reload (other edits in the save apply), and the trial drops
  it from a config restored on resume. Delete the line; nothing refuses it.

Respect intentional-stop and pause markers. Before a change whose effects survive a
config revert, preserve enough state to recover: weights, optimizer, PID and replay,
plus their provenance. Ray can prune checkpoints, so copy long-lived evaluation
baselines outside its managed tune directory. Keep run output and large artifacts
out of commits.

Budget CPU, GPU memory and disk alongside existing jobs. No simulation count or GPU
allocator fraction guarantees an arena is safe next to training. Pytest defaults to
two torch threads for this reason; keep that default on a shared machine.

## Experiments and evidence

Use [experiment records](docs/experiments/README.md) as the primary index. Each new
experiment gets `docs/experiments/YYYY-MM-DD-slug.md`, with its preregistration and
subsequent readouts together, plus a link in the index. Publish completed records
and their compact supporting evidence on `main`, with locations and identities for
external bulk artifacts; do not leave the only useful record in a local scratchpad.
The old [ledger](docs/experiment_ledger.md) is frozen historical evidence: search relevant
entries and gotchas, without loading the whole file or appending new work there.

Before committing training compute or changing the live distribution, record the
hypothesis, baseline/control, deciding metric, success/kill rule, compute budget,
readout horizon and recovery plan. Choose these for the question using the evaluation
protocol; a screen does not automatically require a training run or a fixed-size arena.
Existing authorization covers work within that scope and budget. Resolve ordinary
implementation choices without a new approval gate.

Keep one data-affecting intervention per readout window where practical; record
confounds when overlap is necessary. Bank raw observations and their source, shard,
game and position identities alongside engine/build/search settings. Reuse those
observations when correcting an estimator. Cluster correlated measurements at their
sampling unit; game IDs are not necessarily unique across shards or corpora.

Verify the producing code, effective settings and artifact lineage before a verdict.
Record the readout against the precommitted rule, including uncertainty or an unread
status when evidence is insufficient. Negative results are conditional on the model,
data and horizon tested. Calibration, teacher agreement and throughput do not by
themselves establish playing strength.

## Semantics worth knowing

- Changes to the WDL blend's SF share need a fresh controlled comparison. The ledger's
  2026-08-23 operator note rejects the old uncontrolled removal result as mechanism
  evidence; a sharper teacher-fit score is also insufficient to establish strength.
- `policy_sf` predicts the opponent's reply at P1 after the network's move. It is not
  a teacher distribution over the network's current moves.
- MCTS uses the `wdl` value head; `sf_eval` and `categorical` are auxiliary.
- When designing a new launch, give the Syzygy tablebases to every engine or label
  path that can probe them, including external reference engines (owner
  instruction); several scripts default to none. A registered experiment, and any
  chain compared with banked results, keeps the tablebase settings its record
  states; changing them mid-chain is a recorded data-affecting change. Otherwise run
  without tablebases only as an explicitly authorized, labelled control, never by
  default. The directory names
  misstate their contents; the production pair and per-consumer semantics are in
  [development](docs/development.md#tablebases).
- Higher PID `wdl_regret` permits worse Stockfish moves and makes the opponent weaker.
  Best-move-based labels are distinct from the handicapped move actually played.
- `wdl_regret` measures the agent (network plus search), not the network. The PID
  holds winrate at `sf_pid_target_winrate` by moving regret and, in its second stage,
  `sf_nodes`, so difficulty is regret *and* nodes. A search change
  (`gumbel_c_scale`, `gumbel_policy_temp`, `mcts_simulations`, `gumbel_topk`, root
  transform), a target-winrate change or a restart that restores older PID state
  moves them without any change in the weights. Read regret as a network signal only
  while those are frozen, and always together with `sf_nodes`.
- Search action IDs and network policy indices are different spaces. Use shared
  mappings in `moves/torch_maps.py`; preserve encoding and history metadata across
  checkpoints, replay and evaluation.
- Count tied parameters once. A naive `state_dict` element sum counts shared Smolgen
  weights repeatedly; architecture regression tests measure the actual model.
- Production uses `train_views_per_ingested_position`; the old
  `train_views_per_position` name is rejected and used a different denominator.

## Implementation and review

Follow nearby code and use tests that demonstrate the affected behavior, especially
configuration propagation through the real worker path. This project's recurring
failure is a value that is accepted but silently ignored. Ask what observable result
proves the intended effect. [Development](docs/development.md) defines validation by
change scope; avoid repeated full suites after checks pass without a new reason.

Local lint matches CI only from the locked environment; any other torch gives
different basedpyright findings in both directions. Per machine, then per worktree:

```bash
UV_PROJECT_ENVIRONMENT="$LINT_VENV_DIR" uv sync --locked --extra dev --extra cpu --no-install-project
"$LINT_VENV_DIR/bin/python" setup.py build_ext --inplace    # unbuilt extensions do not resolve
CAE_LINT_VENV="$LINT_VENV_DIR" ./scripts/lint.sh            # bare run; judge by exit code
```

Run pytest with the CPU build: `"$LINT_VENV_DIR/bin/python" -m pytest` (torch +cpu, as
CI). On a WSL2 GPU host, `tests/conftest.py` refuses a CUDA torch build (even a CPU
`backward()` opens `/dev/dxg` and stops a GPU job's guard) and hides the GPU. Override
with `CAE_TEST_ALLOW_CUDA_BUILD=1` / `CAE_TEST_GPU=1` only when no GPU job is running.

Delegate bounded independent work when useful, with clear ownership and enough
context to judge it. Inherit the selected model unless the task warrants another;
there is no fixed worker count or requirement to predesign every implementation.

Finish what you find. When work is identified and nothing blocks it — a review
finding outside the PR's scope, a cleanup, a follow-up — do it in the same session, in
a new PR or through a delegated implementer if that is cleaner. "Later" is acceptable
only with a named, real blocker (a live run that must not move, a destructive step
awaiting the owner's go-ahead — and then ask at once). Before a final report, close
every thread opened earlier in the session or state its blocker.

Open PRs ready for review unless requested otherwise. Use a separate reviewer for
consequential changes; the author is not an independent review. If independent review
is unavailable, label the self-review and its limits. Address findings or explain why
they do not warrant a change. Review evidence can be in comments, review bodies and
inline threads; `reviewDecision` alone cannot establish review status. Paid or external
review services are optional. For requested Grok reviews, use an available Grok
review Skill and its disposable-snapshot wrapper, preserve the raw result, and verify
its findings. Report checks and material limitations accurately.

## Optional workflows

Repository Skills live in `.agents/skills/`; `.claude/skills` links to the same files.
Load only the workflow relevant to the task:

- `experiment-readout`: banked-data analysis, preregistration and readouts.
- `live-run-change`: changing or recovering an existing long-running job.
- `independent-review`: reviewing a diff or reconciling PR review findings.

These Skills describe reusable methods. Repository-specific constraints stay here;
commands and operating details stay in the linked documentation.
