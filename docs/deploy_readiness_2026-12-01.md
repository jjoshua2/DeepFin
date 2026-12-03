# Deploy readiness: live `ops/live-20260725` → `main` (2026-12-01)

Read-only audit. Nothing was deployed, restarted or edited in the live checkout.
Revisions: live `a38988814` (2026-09-02, plus uncommitted edits), main `095880d06`
(2026-12-01 16:57 -0500). `<live>` = the pinned live checkout, `<wt>` = a main worktree,
`<livewt>` = a detached worktree at `ops/live-20260725`, `<trial>` =
`runs/pbt2_small/tune/train_trial_dea5e_00000_0_lr=0.0000_2026-08-16_12-38-11`,
`<archive>` = the external-volume NVMe archive described in the live tree's untracked
`docs/nvme_archive_20260917.md`. Every probe below ran on CPU (`CUDA_VISIBLE_DEVICES=`),
on copies, with `PYTHONPATH=<wt>` (or `<livewt>`) and the import path checked.

## Blockers and owner decisions, first

1. **The live run's weights are not on local disk.** The run is dormant: last Ray
   checkpoint `checkpoint_000727`, written 2026-08-20 20:21 (`trial_meta.json`:
   `global_iter` 1719, `owner_trial_id` dea5e_00000; `trainer.pt`: `step` 187763). On
   2026-09-19 every file over 1 MiB under `runs/` was copied to `<archive>` and deleted
   locally. The local `checkpoint_72[2-7]/` and `ckpt/` dirs now hold only
   `pid_state.json`, `rng_state.json`, `trial_meta.json`; `trainer.pt` and
   `holdout.npz` exist only in `<archive>` (665,660,724 and 2,077,315 bytes), as do
   `best/trainer.pt`, `gate_promoted_model.pt`, `result.json` and the published
   `server/trials/dea5e_00000/publish/latest_model.pt`. The archive was verified by size
   and mtime only, never by checksum (the archive note says so). **On both branches a
   resume would silently train an initialized net**: `_restore_from_ray_checkpoint`
   returns early when `trainer.pt` is missing (`tune/trainable_init.py:192` on main,
   `:183` on live) after it has already restored PID, RNG and trial meta. (Since #1618
   main refuses an incomplete resume; live does not.) Bootstrap runs only when `ckpt is None`.
   *Owner decision A:* restore `trainer.pt` + `holdout.npz` from `<archive>` (and where to).
2. **`train.sh` defaults to main's `configs/pbt2_small.yaml`, which is a different
   recipe and a different net.** It differs from the live yaml in 64 flat keys
   (`mcts_simulations` 100→256, `sf_nodes` 75000→5000, `sf_multipv` 6→40,
   `selfplay_fraction` 0.8→0.5, `w_sf_own_regret` 0→0.7, ...). Its model has
   63,084,128 params (no `aux_policy_head_dim`, `categorical_head_coupled` off,
   `policy_embedding_mode` off). A deploy must set `TRAIN_CONFIG` to a copy of the live
   yaml. Evidence: §2 and §3.
3. **The live yaml addresses the live checkout.** Absolute paths: `tune_replay_root_override`
   (`<live>/runs/pbt2_small/replay`), `distributed_worker_shared_cache_dir`,
   `stockfish_path`, both Syzygy paths, books, FEN lists, era probes, `salvage_seed_pool_dir`.
   `work_dir: runs/pbt2_small` is RELATIVE. Launched from a separate checkout as is, the
   run gets a new Ray experiment dir with no checkpoint. It then warm-starts from
   `salvage_seed_pool_dir` (`data/salvage/bt4heads_iter100_20260815`) while it
   reads/writes/trims the live replay dir. That is not a resume, and the live tree is not
   left untouched. Two referenced paths are missing: `bootstrap_checkpoint`
   (`scratchpad/scaleup/gateread/boot_snap_recheck_0711_0404.pt`, used only on a fresh
   start) and `data/harvest/blindspot_live.txt` (an output path).
   *Owner decision B:* resume in place (writes into `<live>/runs/`) or resume from a copy
   under `chess-artifacts/` (recommended: the original stays as the rollback).
4. **Selfplay and label numerics differ on the production path, by an unmeasured
   amount** (§5 items 1–4). This audit cannot certify byte identity:
   `scripts/bench_selfplay_identity.py` exists only on main and needs the GPU and
   main's strict-TB contract. *Owner decision C:* accept main's search/label fixes as
   one data-affecting change for the first readout window (Confounds line), or require
   a GPU identity/footprint measurement first.
5. Not blockers: config schema (0 unknown keys), checkpoint format (loads exactly),
   PID/RNG/LR state (restores identically), replay shards (read unchanged).

## 1. Divergence

- `git -C <wt> merge-base ops/live-20260725 origin/main` = `a38988814` = live HEAD.
  `rev-list --count`: **0 commits on live that are not on main**, 3713 on main that are not
  on live. There are no live-only commits, so none lack a main PR.
- Tracked files modified in `<live>` (blob hash of every tracked file vs
  `ls-tree ops/live-20260725`, via `git -C <wt> hash-object --no-filters`). Six files,
  all outside `chess_anti_engine/`, `configs/`, `scripts/` and `tests/`. **The live yaml
  is byte-identical to the commit** (md5 `2f045bec…`).
  `AGENTS.md` is a 2-line pointer rewrite (same meaning). `CLAUDE.md` (mtime 2026-11-10)
  is an operator rewrite carrying the "pinned live deployment" and three-category yaml
  rules; **main's `CLAUDE.md` has no such section** (`grep -c` = 0). Four `scratchpad/`
  instrument edits (an exported `CHESS_LIVE_PRODUCTION_CONFIG`, a `policy_temp` prior
  fix, arms E/F/G, a support-geometry printout) have no main equivalent, because main no
  longer tracks `scratchpad/`. Only `CLAUDE.md` matters to a deploy.
- Untracked code in `<live>`: four scripts not on main (`bench_aot_startup_lazy.py`,
  `topup_c17_post_arm.sh`, `vr_game_ply_breakdown.py`, `vr_loss_share.py`); none is on
  the training path.

## 2. Config compatibility (live yaml against main's schema)

All checks ran on a copy of the live yaml.
- **(a) Unknown to main's schema: none.** `flatten_run_config_defaults(yaml.safe_load(copy))`
  under `<wt>` returns 329 flat keys, and `TrialConfig.from_dict(...)` returns OK. The
  launch-path checks also pass: `load_yaml_file`, `check_dynamic_relations_transport`,
  `reject_dead_config_keys` (the dead `fpu_reduction: 1.2`/`fpu_at_root: 1.0` and
  `gate_threshold/interval/mcts_sims` sit at their inert values, which are tolerated),
  `reject_sf_budget_topology`, and `enforce_startup` (returns `legacy`: no strict-RL keys).
  Startup `_reload_yaml_into_config` behaves the same on both branches, and a second
  live reload changes 0 keys.
- **(b)/(c) split, by mutation.** Each of the 331 nested keys was set to absurd probes
  (±1e9, a fractional int, `"__bogus__"`, non-bool) and the dry-run repeated. On main,
  43 keys reject every probe, 17 reject some, and **271 accept every probe at load**
  (per section: root 12, model 16, stockfish 37, selfplay 69, train 56, tune 81). Live
  code: 7 / 15 / 309. Main adds load-time checks for 38 keys: booleans, `train.lr`
  (negative refused, `lr: 0.3` still accepted), `sf_pid_min/max_nodes`,
  `exploit_replay_share_fraction`, `selfplay.mcts`, `pb2_bounds_lr`. **Every current live
  value passes them.** No check was removed.
- **Interpretation: same values on both branches.** The realized configuration was
  computed on both branches from the same copy: `run.main()` up to `run_tune` (captured
  `base_config`), then `TrialConfig.from_dict`, `build_recommended_worker` (the worker
  manifest) and `trainer_kwargs_from_config`. **Every key present on both sides has the
  identical value at all four layers.** So no key was renamed, rescaled or re-defaulted
  for this yaml.
- **Keys main adds that the live yaml lacks, and the value each realizes:**
  `bootstrap_handoff_mode` `legacy`; `bootstrap_checkpoint_sha256`,
  `bootstrap_model_contract`, `rl_startup_intent`, `rl_startup_contract` `None`;
  `syzygy_outcome_mode` `rule50_v1` since #1631 (it was `theoretical_wdl` when this
  audit was written; see the correction below); `gumbel_root_full_width` `False`; `grad_clip_mode` `zclip` (the live
  trainer's only mode); `distributed_stop_selfplay_before_training` `False` (live
  behaviour is concurrent selfplay); `distributed_upload_compact_buffer_bytes/_uploads`
  0 (off); `worker_self_register_max_accounts` not needed (`worker_self_register` is
  absent, so `False`); `sf_pid_nodes_ease_step_frac` 0.0 (same default, already read on
  live). **None of these defaults changes the live recipe, except
  `syzygy_outcome_mode`.** ⚑ Correction (#1631, owner decision 2026-12-01): an absent
  key now realizes `rule50_v1` -- cursed wins / blessed losses are draws, tablebase wins
  count only at a reset clock, in adjudication, label rescoring and the in-search probe.
  That IS a data-affecting change. Keeping the old labels needs an explicit
  `syzygy_outcome_mode: theoretical_wdl` (step 3). Switching the live run to `rule50_v1`
  needs its own experiment record (step 4 and `docs/operations.md`). Pinning the other
  keys explicitly in the deploy copy is still cheap insurance. Main drops `syzygy_policy` from argparse
  (live realized `False`) and `fpu_*` from `TrialConfig` (they were inert).

## 3. State compatibility

Each probe loaded the archived `checkpoint_000727/trainer.pt` read-only, on CPU.

| State | Main can restore it? | Evidence |
|---|---|---|
| Model | **Yes, exactly.** | Main builds the live yaml's net at **61,444,448** params with state-dict shapes and `ModelConfig` identical to live code. `trainer.pt` `arch._schema_version` 20 = main's `ARCH_SCHEMA_VERSION`. `resume_model_config_from_arch` equals the config arch. Missing 0, unexpected 0. After `Trainer.load`, all 494 tensors equal the checkpoint. |
| Optimizer / schedule / ZClip | **Yes.** | Keys `arch, model, opt, opt_param_names, peak_lr, scheduler, step, zclip`. `AuroraWithAuxAdam` with 479 states, `step` 187763, `peak_lr` 3e-5, scheduler `last_epoch` 80. Group LRs after load and after `set_peak_lr(3e-5)` are `[6e-5, 3e-6, 3e-6, 3e-6]` on **both** branches (full JSON identical), so `04270b12e` and `27b1aaeff` do not move this run's LR. |
| PID | **Yes, identical.** | `pid_from_config` + `load_state_dict(pid_state.json)`: `state_dict()` byte-equal across branches, `restore_fallbacks` 0, `nodes` 75000. |
| RNG / trial meta | Yes (same sidecar names and format). | `rng_state.json` is a numpy PCG64 state. `trial_meta.json` has `holdout_frozen: true`, `current_window` 1.5M. |
| Holdout | Yes (legacy path). | Main adds a `holdout_rows_saved` marker to `trial_meta.json` on its next save. Absent marker = legacy accept. **One-way-ish:** per main's docstring, old code ignores the marker. |
| Replay shards | **Yes, read unchanged.** | 807 `shard_*.zarr` (2.14 GB) are intact locally (their chunk files are under 1 MiB, so they were never archived). A copy of 6 shards was opened with main's `DiskReplayBuffer(read_only=False)`: 10,963 rows, batch `x` (64,175,8,8), 89 arrays, the same as live code. `diff -r` shows main only adds `.writer.lock`. Whether live code reads shards *written* by main (a rollback after main has written) was not tested. |
| Server state | Format unchanged. | `users.json` schema `{user:{disabled,hash_b64,iterations,salt_b64}}`, same reader. `seed_dole_gate.json(.winners.json)` keyed `dea5e_00000`, which main's exact match (#1192) finds. `quarantine/` empty. `worker_cache` is rebuilt by digest. |
| Ray experiment | Same Ray needed. | `tuner.pkl` + `experiment_state-*.json`. The live process ran `/usr/bin/python3` + `~/.local` (Ray 2.53.0, torch 2.11.0, per `<trial>/error.txt`), not the shared venv (Ray 2.54.0, torch 2.10.0). |

**Why the param counts differ (61,444,448 vs 63,084,128): the yaml, not the code.**
Main's code on the live yaml gives 61,444,448. Main's code on main's yaml gives
63,084,128 (+6 `value_categorical.*`, −4 `policy_embedding.*`/`value_categorical_coupled.*`,
and `policy_soft`/`policy_sf` `q`,`k` widen 128→512). So no migration is needed.

## 4. Compiled extensions and environment

- Main needs 6 extensions (`_lc0_ext`, `_features_ext`, `_mcts_tree` at ABI 11, `_nnue_ext`,
  `_perft_ext`, `_tb_ext`). Live has 4. `run.py` calls `require_c_core` and refuses
  stale or missing builds. `train.sh` runs `check_c_extensions_fresh.py
  --min-gcc-major 15 --require-production-recipe --check-symbols`.
  `python3 scripts/build_production_extensions.py` in `<wt>` (GCC 15.3, native, LTO)
  took 40 s. Afterwards `require_c_core` and that check passed under both
  `/usr/bin/python3` and the shared venv.
- Packages: main's training path imports cleanly in the shared venv (`run`,
  `tune.harness`, `tune.trainable`, `server.app`, `server.run_server`, `worker`,
  `worker_pool`). `msgspec` and `zstandard` are never imported on it (only
  `source/checkpointed_*`, which is offline). `/usr/bin/python3`, the interpreter
  `train.sh` actually uses, already has both (0.20.0 / 0.23.0), plus numpy 1.26.2. Main's
  `[dev]` pins (numpy 2.2.6, torch 2.14.0) apply to lint/CI only. CI runs 3.13 plus a
  pinned 3.10 join-race leg. Production is CPython 3.10.12. `requires-python
  >=3.10.12` holds.
- **Import hazard:** `~/.local/.../__editable__.chess_anti_engine-0.0.2.pth` maps
  `chess_anti_engine` to `<live>`. Any process that does not have the deploy checkout
  first on `sys.path` runs live code. `train.sh` exports `PYTHONPATH=.`, and main spawns
  server/worker/broker with `cwd=_REPO_ROOT` and `-m`, so those children resolve to the
  deploy checkout. Ray trial actors were not verified. Check every PID's loaded
  `.so` (`grep _mcts_tree /proc/<pid>/maps`).
- **Shared markers:** both branches' `train.sh` use `/tmp/chess_training.{log,pid,intentional_stop}`.
  Never run two checkouts' `train.sh` at once.
- **Do not disturb (Codex runtimes):** `<live>/chess_anti_engine/encoding/_lc0_ext*.so`
  (sha256 `0ac5c57b…`) and `mcts/_mcts_tree*.so` (`cd89a4c6…`) are pinned by hash.
  `<live>/scratchpad/gpu0_experiment.lock` is pinned by inode. Also pinned:
  `<live>/data/syzygy_*`, `runs/matches/*.epd`, the `DEEPFIN_STOP` path. A separate
  checkout must never rebuild `.so` files in `<live>`, never recreate the lock, and
  never move `data/`.

## 5. What main changes in live behaviour (risk order, production paths only)

Each item is labelled as either a bug fix with no recipe change, a change that needs the
owner, or unknown. The basis is each commit's diff and message, read against the keys
this yaml exercises.
1. **Search V6 integration `0df978895`**: it touches `_mcts_tree.c`, `gumbel_c.py`,
   `selfplay/network_turn.py`, `stockfish_turn.py` and `stockfish/uci.py`. It also brings
   root-reuse priors and history-safe TT reuse (`4e3208612`, `be637bc90`, `6a22425a4`).
   **Unknown.** It changes the selfplay data path, and no identity measurement exists
   against `a38988814`.
2. **SF teacher labels:** `27a5d560f` drops aspiration-bound scores from the snapshot.
   `ceebf0e75` keeps MultiPV root identity after bound reranking. `844a702bf` clamps a
   kept score to a contradicting newer bound (61/109 bound-ending searches at 75k nodes).
   **Bug fixes that change `policy_sf`/WDL-blend targets** on bound-ending searches.
   Data-affecting.
3. **Label coverage:** `f1bf61834`/`aef53a457` keep SF labels at the pending-queue cap,
   and `25f4020b2` restores pending labels after resume. Previously these rows fell back
   to the game outcome for the SF value component. **Bug fix, data-affecting.**
4. **Root pruning** `00e4077ca`/`d245b886f`: never prune a winning root to one move, and
   play a pruned draw. Measured 3.1 stored-target and 1.2 played-move changes per 10k
   plies. **Bug fix, data-affecting (small).** Buffer-full flush `8f1d404f5` is
   byte-identical when the cap does not bind. **Bug fix.**
5. **PID:** live node bounds are applied on zero-curriculum iterations (`0f76ed6b7`), and
   node bounds are validated at load (`c9c7a29ab`). **Bug fix.** PID state restores
   identically (§3).
6. **Seed dole:** exact trial-id match (#1192, `2c94104ed`) replaces the suffix match at
   live `distributed_runtime.py:526-531`. With the single trial keyed `dea5e_00000` both
   select the same entry. **Bug fix, no change for this run.**
7. **Trainer resume LR** (`04270b12e`, `27b1aaeff`, `f958c35cb`): measured identical for
   this checkpoint. SWA fixes do not apply (`swa_start: -1`). NAdam scalars do not apply
   (`aurora`). **No change.**
8. **Ingest accounting** `2784ef3a8` (train rows only feed the step budget): **no change
   while `holdout_frozen` is true**; the budget moves if the holdout ever unfreezes.
9. **Replay/server hardening:** writer lock, sealed-zarr validation, upload-receipt
   persistence, ban-list strictness, stale-inbox pruning (`eb65af9c1`, which deletes
   stale shards in active user dirs). **Bug fixes, operational.**
10. Not applicable: puzzle/arena PUCT→Gumbel (`8563c1f34`; `puzzle_interval: 0`) and the
    `games_per_iter_start` sentinel (`93db1f67b`; ramp 0).

## 6. Deploy plan (separate checkout) and rollback

Do not run it until owner decisions A–C are made. Every step is gated on the one before it.
1. **Freeze the rollback first (no live writes).** Create `chess-artifacts/deploy-<date>/rollback/`.
   Copy into it: the complete `<trial>/checkpoint_000727/` (local sidecars plus `<archive>`
   `trainer.pt` and `holdout.npz`), `<trial>/ckpt/`, `best/`, `gate_state.json`,
   `best.json`, `params.json`, `runs/pbt2_small/tune/{tuner.pkl,experiment_state-*}`, the
   807-shard replay dir, and `server/{users.json,users.stats.json,seed_dole_gate.json*}`.
   Record sha256 of every file. Load-test `trainer.pt` with the §3 probe: it must give
   step 187763 and all 494 tensors equal. Weights, optimizer, scheduler, ZClip, PID, RNG,
   sampler window and replay then sit together in one place. `train.sh salvage-export
   --top-n 1 --metric training_iteration` cannot do this today, because
   `tune/salvage.py:134` skips checkpoints without `trainer.pt`. Run it only after
   decision A has restored the weights.
2. **Deploy checkout:** `git worktree add <deploy> <pinned main sha>` (not a branch tip).
   Run `build_production_extensions.py` there (≤4 cores), then
   `check_c_extensions_fresh.py` (exit 0).
   ⚑ Since the stale-build follow-up to #1658, that gate (and so `train.sh start` /
   `restart` and `graceful_restart.py`) also compares each `.so` with the build record
   beside it (`<ext>.so.build-record.json`: sha256 of the `.so` and of every source).
   It refuses a `.so` whose record is missing, whose sources changed, that was replaced
   after its build, or that was built with a sanitizer. **The live `.so` files have no
   records**, so never copy them into `<deploy>`. If a launch prints `no build record
   beside …`, the one-time procedure is: in `<deploy>` (never in `<live>`, whose `.so`
   files are pinned by hash), run `python3 scripts/build_production_extensions.py`,
   which compiles every extension and writes its record, and then re-run
   `PYTHONPATH=. python3 scripts/check_c_extensions_fresh.py --min-gcc-major 15
   --require-production-recipe --check-symbols` (exit 0). The gate never rebuilds
   anything itself. The rollback in step 6 runs live code from `<live>`, whose own gate
   does not read records, so it is unaffected.
3. **Config:** resume under a COPY of the live yaml: `<deploy>/configs/pbt2_small_live.yaml`,
   with `TRAIN_CONFIG` set to it. Main's own yaml refuses (#1618): it changes 3
   config-owned model keys and would re-initialise or drop 18 tensors, `policy_embedding`
   among them. A migration needs `CAE_RESUME_ACCEPT_MIGRATION=<exactly the changed keys>`
   and its own record; leave it unset here. Per decision B, point `work_dir`,
   `tune_replay_root_override` and `distributed_worker_shared_cache_dir` at copies under
   `chess-artifacts/`, not at `<live>`. Add explicit `syzygy_outcome_mode: theoretical_wdl`
   (mandatory since #1631 unless the deploy is ALSO the recorded switch to `rule50_v1`;
   without it the labels change at launch),
   `gumbel_root_full_width: false`, `grad_clip_mode: zclip` and
   `distributed_stop_selfplay_before_training: false`. Re-run the §2 dry-run and the
   realized-config capture on the final file, and diff the result against this audit (0
   value changes expected apart from paths).
4. **Experiment record** (CLAUDE.md rule 1): a main-branch record naming the hypothesis,
   control (iteration 1719 net), one yardstick and the kill rule, plus a Confounds line
   for §5 items 1–4. Switching the labels to `rule50_v1` is a separate data-affecting
   change with its own record (fields in `docs/operations.md`, "Tablebase labels
   change on restart"), in its own readout window, not folded into the deploy.
5. **Launch:** only with the GPU free, no other `train.sh` live, and the owner's go.
   Run `TRAIN_CONFIG=... ./scripts/train.sh start --resume` from `<deploy>`. Then
   verify: the first result row has `startup_source: checkpoint`, trainer step 187763
   and PID nodes 75000;
   `/proc/<pid>/maps` shows `.so` files from `<deploy>`; the first iteration's realized
   `lr` group values match §3.
6. **Rollback:** stop via `train.sh stop` from `<deploy>`. Restore the frozen copy from
   step 1 into the original layout, then start live code from `<live>`. Model, optimizer,
   RNG, sampler state, schedule and PID return together. Two caveats remain. Replay rows
   that main wrote meanwhile are not removed unless the replay dir is restored too, and
   live code reading main-written shards is untested. The `holdout_rows_saved` marker is
   ignored by live code.

**If decision A is "do not restore the archive":** main cannot take over the run's
state, and the deploy is a new run. That would lose the iteration-1719 net (trainer step
187,763), its Aurora moments, LR schedule position, PID
difficulty history (nodes 75000, EMA winrate 0.500) and holdout. The replay window
(1.5M rows) and the tuner history can still seed a fresh trial.
