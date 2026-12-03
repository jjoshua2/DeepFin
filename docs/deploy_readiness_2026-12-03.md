# Deploy readiness: live `ops/live-20260725` → `main` (2026-12-03)

**What this is.** A refresh of `docs/deploy_readiness_2026-12-01.md`, written as a GO/NO-GO checklist an
operator can execute. Each item gives the observation that proves it.

**What was done.** Read-only audit. Nothing was deployed, restarted or edited in the live checkout. Every
probe ran on CPU (`CUDA_VISIBLE_DEVICES=`), on copies.

**Revisions:**
- live `a38988814` (unchanged since the last report; the live yaml md5 is still `2f045bec…`);
- main `d8701c0ff`, audited; refreshed to `a7146ec4b` (#1671 merged). Between the two, the only
  production-path code changes are #1671 (the resume check deletes nothing) and #1676 (the opt-in
  `in_tree_twofold` repetition rule: C and search code, inert under the default `any_twofold`, but the
  `_mcts_tree` extension must be rebuilt in the deploy checkout, which §4 requires anyway). The rest is arena,
  UCI, match tooling, tests and docs.

64 PRs have merged since the 12-01 report (base `095880d06`).

**Shorthand used below:**
- `<live>` is the pinned live checkout.
- `<trial>` is `runs/pbt2_small/tune/train_trial_dea5e_00000_0_lr=0.0000_2026-08-16_12-38-11`.
- `<archive>` is the external NVMe archive (`/mnt/e/chess_nvme_archive_20260917`).
- `<copy>` is a copy of `<live>/configs/pbt2_small.yaml`.
- `<pinned>` is that copy plus the one pin line in §2.

## Verdict first

**NO-GO today, on five blockers (§7).** Four are cheap to clear; one is a code fix before resuming from a copy. With them cleared and the pins below, I put
the chance that a restart onto main comes up and trains 24 h without intervention at **≈ 55 %**.

The config, the checkpoint and the extensions all pass on CPU. **What nobody has run is main's distributed
loop on the GPU at production scale.** It is 3,700+ commits past the live code, and the CPU checks below
cannot see that part.

## 1. Schema (CLAUDE.md category (a): fatal at launch)

| Check | Result | Observation |
|---|---|---|
| Live keys unknown to main's schema | **none** | The dry-run on `<copy>` under main gives `flatten_run_config_defaults(yaml.safe_load(open(copy)))` → 329 flat keys, then `TrialConfig.from_dict(...)` → OK. |
| Full launch path (`run.main()` up to `run_tune`) | **passes** | Probe: `require_c_core` stubbed, `run_tune` captured. Under main, `load_yaml_file` (the #1634 boolean checks), `validate_config` and `check_dynamic_relations_transport` all accept `<copy>`. So no live value fails the new on/off validation. |
| Keys main requires that live lacks | **none required** | The absent keys realize the same values as on 12-01. One exception: `syzygy_outcome_mode` (§2). |
| Defaults or meanings changed since 12-01 | **one key** | The realized config of `<copy>` was diffed between main `095880d06` and `d8701c0ff` at three layers: `base_config` (396 keys), `TrialConfig` (284 fields) and `trainer_kwargs_from_config` (96). The only change is `syzygy_outcome_mode: theoretical_wdl → rule50_v1`. The 12-01 audit had already shown `095880d06` realizing live code's values for this yaml. |
| `<pinned>` vs the 12-01 realization | **identical** | The only differences are `_yaml_config_path` and the added key. |
| **`<pinned>` under LIVE code** | **REFUSED** | Live `a38988814` raises `Unknown keys in yaml 'selfplay:' section: ['syzygy_outcome_mode']`. **Never add the pin to `<live>/configs/pbt2_small.yaml`.** Live code would refuse it at launch (category (a)), and a mid-run reload would be rejected. The pin goes only in the deploy copy. A rollback onto live code must use the original yaml. (`docs/operations.md` said the key "is valid on old and new code". That holds for main before #1631, not for live; this PR corrects it.) |

## 2. Recipe changes a restart onto main would make

Each row gives the old behaviour, main's default, the line that preserves the old behaviour, and the owner's
position.

| Change | Live behaviour | Main default | Pin to keep live | Owner | Production effect |
|---|---|---|---|---|---|
| **TB labels, adjudication and in-search probe** (#1631) | `theoretical_wdl`: cursed wins count as wins, clock ignored | `rule50_v1`: cursed wins are draws; ±2 decisive only at clock 0 | `selfplay:` → `syzygy_outcome_mode: theoretical_wdl` | **Adopt** (2026-12-01: "4 i defintely want") | **Data-affecting.** Needs its own record and window. |
| Game-end draw rule (#1622) | the native C board ends on a **genuine** threefold, or the clock at 100 | `draw_rule=threefold` | none needed (there is no yaml key; adding `draw_rule` is category (a)) | Adopt (TCEC rules) | **None for this loop.** #1622 moves the strict collect, arena and match onto the pair production already plays. `GameConfig` refuses `claimable` off the strict route. Live realizes `any_twofold` search plus genuine-threefold game end on both branches. |
| In-tree repetition rule (#1593) | `any_twofold` | `any_twofold`, unchanged (`gumbel_repetition_draw`). The new rule `in_tree_twofold` is opt-in and off. | none (not a yaml key) | Pending its GPU check (#1624) | None by default. The C extension changed, so rebuild (§4). |
| Q-spread floor (#1650) | `1e-8` | `gumbel_q_spread_floor=1e-8` (opt-in) | none | none | None by default. |
| Zero-row games in the PID's W/D/L (#1639, #1661) | not counted | counted (unconditional) | **no pin exists** | **Adopt** (2026-12-01) | Measured on this trial at 0.05 % of curriculum games, winrate +0.00003, so negligible at live game lengths. It still changes the PID's sample: put it on the window-1 Confounds line. |
| Mirror rule (#1625) | mirror every row (`all`) | simple_rl `no_castling_rights` | none | Adopt ("fine to do") | **Production trainer unchanged.** Its replay batches are untagged, so they keep `all`. Adopting it in production needs a new production key (not on main). |
| Yaml on/off validation (#1634) | — | 0/1 for a boolean key refused | — | — | Every live value passes (row 2 of §1). |
| Search defaults otherwise | — | — | — | — | No realized search key changed (§1). Code-level changes since the 12-01 report were all opt-in, UCI-only or arena-only (#1619, #1643, #1647, #1617, #1583, #1590). |

**Proposed order** (one data-affecting change per window, each with an experiment record on main before
launch):
- **Window 1: the deploy itself.** Main's code under `<pinned>`. The Confounds line lists:
  - the 12-01 report's §5 items 1–4 (search V6, SF-label fixes, label coverage, root pruning);
  - zero-row counting.
- **Window 2: `rule50_v1`.** **Write** `syzygy_outcome_mode: rule50_v1` in the deploy yaml, then **restart**
  the trial. Use the record stub in `docs/operations.md`. Two things that do *not* switch it:
  - **Deleting the pin line.** Ray's saved trial config keeps `theoretical_wdl`. The resume patch never
    overwrites a saved key outside `_TOPOLOGY_KEYS`, and the startup reload only adds or updates keys, with
    one WARNING ("delete does not revert"). Reviewer E reproduced this by probe on #1675.
  - **A mid-run edit.** The key is in `_LIVE_RELOAD_SKIPPED_KEYS`, so a live reload skips it.

  **Adoption proof:** the first shard written after the restart has `ShardMeta.syzygy_outcome_mode ==
  "rule50_v1"`. Until that holds, the window has not started.
- **Window 3, if wanted:** the production mirror rule (needs code first) or `in_tree_twofold` (after #1624
  reads).

The same trap applies to every value this checklist changes: give the new value explicitly, never by
deleting a line, and prove adoption by an observation. Every change here has one: the pin (shard meta), paths
(§7 table) and the rollback (the frozen original, never the copy main touched).

Folding `rule50_v1` into window 1 is possible but costs attribution: a step in regret or winrate at the
boundary could then come from either change.

## 3. Resume

| Restart | What happens on main | Observation |
|---|---|---|
| **First:** from live `checkpoint_000727` (pre-#1627) | Strict resume restores model, optimizer, scheduler, ZClip, PID and RNG. Replay check: `unrecorded` (WARNING, no check, nothing deleted). torch RNG: `unrecorded` (WARNING). | `scripts/strict_resume.py` from main `d8701c0ff`, re-run at `a7146ec4b` with freshly built extensions (same result; the §1 dry-run also re-passes at 330 keys), under `/usr/bin/python3` (the interpreter `train.sh` uses: torch 2.11.0+cu128, Ray 2.53.0). Inputs: copied sidecars, archive `trainer.pt`/`holdout.npz` by symlink, `<pinned>`. Result: `startup_source=checkpoint step=187763 tensors=494 equal=494 missing=0 skipped=0 unexpected=0 opt=True sched=True zclip=True`, `_SqrtReleaseLRScheduler` with every position field, `replay_identity=unrecorded`, `pid_nodes=75000`, rc 0. |
| **Second:** from a checkpoint main wrote | `trainer.pt` carries `torch_rng` (restored, or CPU-only on a CPU resume). `replay_identity.json` is checked against the replay dir before the buffer opens. Newer shards and oldest-first trimming pass; a hole, a changed count or a foreign shard refuses. The refusal prints `CAE_RESUME_ACCEPT_REPLAY=<fingerprint>` to accept the directory as it is. | Unit-tested on main (`tests/test_resume_replay_and_torch_rng.py`). Not run at production scale. |
| **Dependency (cleared)** | #1671 merged at `a7146ec4b`. Before it, main (with #1664) deleted the oldest replay shard at resume when a stat reported a file missing (ENOENT), which on a FUSE mount or a damaged shard could delete an intact one. The check now deletes nothing and still refuses the unreadable cases. A half-deleted oldest shard it accepts is left in place and recorded as `resume_replay_short_shards` in `trial_meta.json` and the result row. | #1671: CI green, Codex clean, reviewer E MERGE. |

**Still true from 12-01** (re-checked):
- `<trial>/checkpoint_000727/` holds only `pid_state.json`, `rng_state.json` and `trial_meta.json` locally.
- `trainer.pt` (665,660,724 B) and `holdout.npz` (2,077,315 B) exist only in `<archive>`.
- Main refuses a resume without `trainer.pt` (#1618); it does not silently initialize a net.

## 4. Launch gates

| Gate | State | What to do |
|---|---|---|
| Extension freshness (`train.sh` → `check_c_extensions_fresh.py --check-symbols --require-production-recipe --min-gcc-major 15`) | **Still mtime-only** on main. A `.so` copied in from another tree is newer than its sources, so it passes. The build-record check (#1658, sha256 of the `.so` and every source) runs only in `tests/conftest.py` and the UCI selfcheck. | Build in the deploy checkout: `python3 scripts/build_production_extensions.py`, under `flock …/LINT.lock`, -j1. Never copy `.so` files. Then run both checks: (1) `check_c_extensions_fresh.py` with the flags above (exit 0); (2) the build-record check, e.g. `pytest --co -q tests/test_param_count.py`, whose last line must read `6 of 6 built extension(s) match their build records`. Both passed in the audit worktree. Main has 6 extensions; live has 3 `.so` files and no build records. |
| Live `.so` files | Pinned by sha256 for Codex runtimes. | **Never rebuild in `<live>`.** The deploy checkout has its own. Import hazard: `~/.local/.../__editable__.chess_anti_engine-0.0.2.pth` still maps the package to `<live>`. `train.sh` sets `PYTHONPATH=.` (verified: from the deploy dir, `chess_anti_engine.__file__` resolves there). After launch, check every PID's `/proc/<pid>/maps` for the deploy checkout's `_mcts_tree*.so`. |
| C core at launch (`run.py` → `require_c_core`) | passes after the build | Verified under `/usr/bin/python3` with main's `run`, `tune.harness`, `tune.trainable`, `server.app`, `worker` and `worker_pool` imported. |
| GPU gate (#1644, `utils/gpu_gate.py`) | **Not a gate on the training launch.** `train.sh` is on the entry-point list that *other* GPU tools refuse to run beside. With no `GPU_IDLE_BASELINE` file the ceiling is 3,382 + 512 = **3,894 MiB**. An idle desktop at 3,780–3,900 MiB can make arenas or benches refuse spuriously while training is stopped. | The owner writes `~/chess-artifacts/operations/GPU_IDLE_BASELINE` (`idle_mib=<MiB>`, ≤ 4096); agents cannot. |
| GPU occupancy | **A GPU experiment (the RL proof) is running now.** | The live loop needs the whole 5090. Launch only in a slot the owner frees. |
| Tests or tools beside a live run | New rule (2026-12-03): pytest and anything that calls `backward()` must use `~/chess-artifacts/venvs/lint-ci-pin/bin/python` (CPU torch). The shared venv's CUDA build opens the GPU device even on a CPU `backward()`, and a watchdog kills such runs within 15 s. | Operators running tests beside the loop must use that interpreter. |
| Worker cache | Rebuilt by verified digest. | none |
| Server security-event log (#1654, #1659) | **New file** `<server_root>/security_events.log` (0600, 10 MiB × 6 rotation). Server start is not blocked if the file cannot open. | Expect it in the server dir after restart. |
| Sign-in throttle (#1599) | Failures are throttled and cleared on success (owner-accepted). | Workers use a valid password: no effect. |

## 5. Workers and server across the deploy

- **Protocol.** `PROTOCOL_VERSION = 2` on both branches. The exact-match gate admits old workers on a new
  server and vice versa. `train.sh` boots server, broker and workers from the deploy checkout
  (`cwd=_REPO_ROOT`, `-m`), so mixing happens only if a stray live-code worker is still running. Check that
  none is: `pgrep -af chess_anti_engine.worker`; the run has been dormant since 2026-08-20.
- **Shard meta.** Main adds `syzygy_outcome_mode` (a server compaction identity field and part of the worker
  buffer identity) and the zero-row counters.
  - An old shard reads `None`, which means "pre-field, `theoretical_wdl` when TB was on".
  - `None` and `theoretical_wdl` compact separately, and one shard never mixes rules.
  - Under the pin, new shards say `theoretical_wdl`.
- **Suspended in-flight games** (`selfplay_resume_inflight_games: true`).
  - Under the pin, #1631 adds nothing to the resume fingerprint. Under `rule50_v1` it would.
  - Main changed other record-shaping code, so expect live-era records to be refused with `config_mismatch`.
  - Refused files are kept, counted and age out; nothing is replayed under the wrong rule.
- **Replay dir.** Main adds `.writer.lock` and sealed-zarr validation. Live code reading shards written by
  main (a rollback after main has written) is still untested. Resume from a copy (decision B) so the
  original stays the rollback. That is safe only once the driver-derived-key fix is in the deploy checkout
  (§7 blocker 2).

## 6. What a resumed live run would and would not tell us

- **Would tell:**
  - whether main's distributed loop runs stably at production scale on this machine (the open question
    behind the 55 %);
  - whether data, labels, PID and ingest stay healthy;
  - throughput (`~300 s/iter clean` on live);
  - a first window of production data under main's fixes.
- **Would not tell:** playing strength.
  - `wdl_regret` measures net plus search, and the PID spends gains on difficulty. Any step at the deploy
    boundary is a search/label/sample change, not the net (CLAUDE.md).
  - Strength needs the banked arena or BT4 node-odds yardstick against the iteration-1719 net.
- **Not on main:** a recipe shown to gain repeatably. The RL proof (fast-volume) has not yet shown a
  repeatable gain, and the chain plateaued at about +8 over the SL base. A resumed live run continues the
  August recipe on fixed code. It is an engineering check, not the strength lever.

## 7. Blockers, owner decisions, estimate

**Blockers (must clear before restart).** #1671, blocker 1 in the first draft of this report, merged at
`a7146ec4b`.
1. **Weights restored** from `<archive>` (decision A), with sha256 recorded.
   - Then freeze the rollback, as 12-01 §6 step 1: checkpoint, `ckpt/`, `best/`, tuner state
     (`tune/experiment_state-*.json`, `tuner.pkl`), the 807-shard replay dir and server state. Literal
     steps, with training stopped. `L` is the live run dir, `F` the frozen original, and `manifest` the
     proof used by every copy below:
     ```bash
     L=/home/josh/projects/chess/runs/pbt2_small
     F=/home/josh/chess-artifacts/rollback/live_727
     manifest() { (cd "$1" && find . -printf '%P %y %s %T@ %l\n' | LC_ALL=C sort | sha256sum); }
     mkdir -p "$F" && rsync -a "$L/tune" "$L/replay" "$L/server" "$F/"
     for d in tune replay server; do [ "$(manifest "$L/$d")" = "$(manifest "$F/$d")" ] && echo "$d OK" || echo "$d DIFFERS"; done
     ```
     All three must print `OK`. `rsync -a` keeps mtimes and symlinks, so the manifests match exactly.
   - A rollback relaunches live code from this **frozen original**, never from a tree main has resumed.
     Main's saved trial config carries `syzygy_outcome_mode`, which live code does not know.
2. **Resuming from a copy (decision B) is BLOCKED until the driver-derived keys follow the launch.**
   - Ray's saved trial config freezes three keys that the driver writes and the yaml cannot reach:
     - `distributed_server_root` (`<live>/runs/pbt2_small/server`);
     - `distributed_worker_password_file` (`…/server/josh.password`);
     - `distributed_server_url`.
   - On a resume, the driver starts the server at the new root, but the trial keeps the old one. The trial
     builds its inbox and publish dirs from it (`trainable.py:1082-1088`). So workers upload to the new server
     while the trial ingests and publishes in `<live>`. Expect a stall, or selfplay on a net that never
     updates, plus writes into the pinned tree.
   - Reviewer E modelled this with the harness patch step. The code fix is #1685 (overlay the driver-derived keys on resume; refuse a `--resume` with nothing to resume), to be proved with a real `Tuner.restore`.
   - Until that fix is in the deploy checkout:
     - either resume **in place** (decision B = no; writes `<live>/runs` as in August);
     - or wait.
   - Editing the copied `experiment_state-*.json` by hand is not offered as a workaround: it has not been
     verified against a real restore.
3. **Deploy yaml.** Use `<pinned>` copied to the deploy checkout and passed via `TRAIN_CONFIG`
   (`train.sh` defaults to main's yaml, which is a different net and refuses under #1618).
   - Every path below is repointed explicitly (decision B) or deliberately left as it is (in place).
   - Re-run the §1 dry-run and the realized-config diff on the final file; expect 0 value changes apart from
     paths.
   - The live yaml in `<live>` is not touched.
4. **Experiment record** for window 1 on main: hypothesis, control (the iteration-1719 net), one yardstick
   as an exact command, a kill rule, a recovery plan and the Confounds line in §2.
5. **A GPU slot.** The RL proof's GPU experiment must be stopped or finished.

**Paths in the live yaml.** Under decision B each must be given its new value explicitly; deleting a line
reverts nothing.

| Key | Value in the live yaml | Who uses it | Under "resume from a copy" |
|---|---|---|---|
| `work_dir` | `runs/pbt2_small` (relative to the cwd) | `run.py`: Ray experiment path `<work_dir>/tune`. `train.sh`'s `TRAIN_WORK_DIR` only drives its auto-resume test; `run.py` does not read it. | **Must be the copy's absolute path.** **In place it must also be made absolute** (`/home/josh/projects/chess/runs/pbt2_small`): relative, it resolves under the deploy checkout. This is the one path that cannot stay as it is in either case. If it is wrong, `--resume` finds no state and starts a FRESH trial (see the launch gate below; #1685 turns that into a refusal). |
| `distributed_server_root_override` | `<live>/runs/pbt2_small/server` | driver (launch-fixed): the server root, the password file and `server.log`. Its derived key is frozen in the trial (blocker 2). | Repoint to the copy's server dir. With the code fix, the trial follows; without it, it does not. |
| `tune_replay_root_override` | `<live>/runs/pbt2_small/replay` | trial (`replay_exchange.py`): replay shards are written and trimmed here. | Repoint to the copy's replay dir. The trial re-reads it at startup. The #1653/#1664/#1671 replay check then compares against the recorded identity (`unrecorded` for 727). |
| `distributed_worker_shared_cache_dir` | `<live>/runs/pbt2_small/server/worker_cache` | workers and server: cache files written. | Repoint to the copy. Left as it is, workers write into `<live>`. |
| `blindspot_harvest_out_path` | `<live>/data/harvest/blindspot_live.txt` | workers (published in the manifest): appended to. | Repoint to a file under `chess-artifacts/`. Left as it is, workers append into `<live>/data`. |
| `bootstrap_checkpoint` | `<live>/scratchpad/scaleup/…/boot_snap_recheck_0711_0404.pt` | trial, **fresh start only** (startup-only key). It is read, and missing is only a WARNING. | Inert on a checkpoint resume. It matters only when the resume is missed. |
| `salvage_seed_pool_dir` | `<live>/data/salvage/bt4heads_iter100_20260815` | trial, **fresh start only**: full trainer state and PID. | Inert on a checkpoint resume. **This is what a missed resume silently starts from.** |

Read-only inputs (`stockfish_path`, opening books, the FEN list, Syzygy, era probes) may stay pointing at
`<live>`.

**Launch, then a hard GO/abort gate** (owner's go, GPU free, no other `train.sh` live). `<run>` is the
directory being resumed: `<copy>` under decision B (after #1685), or `$L` in place.
1. **Pre-launch.**
   - `ls <run>/tune/experiment_state-*.json` must list files.
   - The pinned yaml's `work_dir` must be exactly `<run>`, an absolute path.
   - Under decision B, make the copy and prove it:
     `rsync -a "$F/" <copy>/`, then `manifest` on `<copy>/tune` and `$F/tune` must be equal, and the same for
     `replay` and `server`.
2. **Launch** from `<deploy>`: `TRAIN_WORK_DIR=<run> TRAIN_CONFIG=<pinned> ./scripts/train.sh start --resume`.
3. **Gate 1: the startup line, before iteration 1.**
   - Why it comes first: the first result row is written only with the first checkpoint, at the end of
     iteration 1 (`trainable.py:1373`). A gate that waits for that row fires after a wrong start has
     already written state.
   - The trial prints its startup source while it opens the buffer, before iteration 1's selfplay
     (`trainable_init.py:1368`). Watch for it:
     ```bash
     until grep -m1 '\[trial\] buffer init: startup_source=' /tmp/chess_training.log; do sleep 10; done
     ```
   - Expected: `[trial] buffer init: startup_source=checkpoint seeded=… len(buf)=…` with `len(buf)` > 0.
   - `startup_source` can be `fresh`, `checkpoint`, `checkpoint_model_only`, `salvage`,
     `exploit_restore` or `exploit_restore_model_only` (`trial_config.py`, `StartupSource`). **Only
     `checkpoint` is GO. Every other value aborts at once (step 5).**
   - If the line has not appeared and an iteration-1 line has, abort as well.
4. **Gate 2: the first result row** (end of iteration 1). It must show **all** of:
   - `startup_source: checkpoint`;
   - trainer step **187763** plus that iteration's steps; never fewer and never a fresh count;
   - PID nodes 75000.

   Also check:
   - `/proc/<pid>/maps` shows `.so` files from `<deploy>`;
   - the first iteration ingests rows (`pos_added > 0` in the trial's status CSV);
   - under decision B, nothing under `$L/server` or `/home/josh/projects/chess/data/harvest` changed mtime.
5. **Abort.** Stop first, from `<deploy>`: `./scripts/train.sh stop`. Then put `<run>` back to the frozen
   original. A wrong start leaves state the next `--resume` would pick up: a new `experiment_state-*.json`
   and a checkpoint in `<run>/tune`, plus replay and server writes. Nothing below deletes anything; the
   wrong start's output is kept in `Q`.
   - **Decision B (copy):**
     ```bash
     Q=/home/josh/chess-artifacts/rollback/aborted_$(date +%Y%m%dT%H%M%S)
     mkdir -p "$Q" && mv <copy> "$Q/"
     rsync -a "$F/" <copy>/
     for d in tune replay server; do [ "$(manifest "<copy>/$d")" = "$(manifest "$F/$d")" ] && echo "$d OK" || echo "$d DIFFERS"; done
     ```
   - **In place: OWNER-APPROVED DESTRUCTIVE STEP.** It replaces the live run dirs. Ask before running it.
     ```bash
     Q=/home/josh/chess-artifacts/rollback/aborted_$(date +%Y%m%dT%H%M%S)
     mkdir -p "$Q" && mv "$L/tune" "$L/replay" "$L/server" "$Q/"
     rsync -a "$F/tune" "$F/replay" "$F/server" "$L/"
     for d in tune replay server; do [ "$(manifest "$L/$d")" = "$(manifest "$F/$d")" ] && echo "$d OK" || echo "$d DIFFERS"; done
     diff <(ls "$F/tune") <(ls "$L/tune") && echo "tune listing identical"
     ```
     `mv` stays on one filesystem (`/home`), so it is a rename.
   - **Proof that the abort worked:** every line prints `OK`, and the `diff` prints `tune listing
     identical`, so no wrong-start `experiment_state-*.json` or checkpoint is left. Fix the cause before
     relaunching.

   On main without #1685, a missed resume writes a new trial seeded from `bt4heads_iter100` with its PID
   state, and nothing refuses it. With #1685, `--resume` that finds nothing to resume raises instead.

**Owner decisions (yes/no):**
- A. Restore `trainer.pt` and `holdout.npz` from `<archive>` and resume the iteration-1719 net?
- B. Resume from a copy under `chess-artifacts/` (recommended once blocker 2's code fix is merged and in the deploy checkout) rather than in place?
- C. Accept main's search and label fixes as window 1's Confounds, with no prior GPU identity measurement?
- D. Keep `theoretical_wdl` for window 1 and switch to `rule50_v1` in window 2 (recommended), rather than
  switching at the deploy?
- E. Stop the RL proof's GPU work for the restart slot?
- F. (Optional, arenas only) write `GPU_IDLE_BASELINE`?

**Estimate: ≈ 55 %** that a restart onto main with `<pinned>` comes up and trains 24 h without
intervention, given the blockers cleared. On CPU, the config, resume, extensions and imports are proven
end to end. What is unproven is the GPU production path.

Top three failure modes:
1. **GPU path on main's code.** `torch.compile` (`max-autotune` trainer, `reduce-overhead` workers and
   broker) on main's model and search code under torch 2.11. Risks: an OOM with 4 threaded workers plus
   broker plus trainer, or a WSL bridge wedge. None of this has run since 2026-08-20.
2. **Selfplay→ingest stall.**
   - Main's server hardening could refuse or quarantine shards: sealed-zarr validation, upload receipts,
     ban-list strictness, stale-inbox pruning.
   - Or the search V6 path could under-produce.
   - Either starves the step budget, and the loop idles rather than crashing.
3. **Operator/state error at the restart.** A path left pointing into `<live>`, the pin missing or put in the
   wrong file, a replay copy that does not match the record (a refusal at the second restart, which needs
   an acknowledgement), or a stray old process sharing `/tmp/chess_training.*`.
