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

**NO-GO today, on five blockers (§7).** All are cheap to clear now that #1685 is merged (`8e0808309`); blocker 2 is the deploy checkout being at main ≥ `8e0808309`. With them cleared and the pins below, I put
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
| **First:** from live `checkpoint_000727` (pre-#1627) | Strict resume restores model, optimizer, scheduler, ZClip, PID and RNG. Replay check: `unrecorded` (WARNING, no check, nothing deleted), so a wrong replay root would open a short buffer without refusing. **Gate 1 covers this:** it compares the opened buffer's `len(buf)` and `tracked_shards` with the counts the freeze recorded (§7, launch). torch RNG: `unrecorded` (WARNING). | `scripts/strict_resume.py` from main `d8701c0ff`, re-run at `a7146ec4b` with freshly built extensions (same result; the §1 dry-run also re-passes at 330 keys), under `/usr/bin/python3` (the interpreter `train.sh` uses: torch 2.11.0+cu128, Ray 2.53.0). Inputs: copied sidecars, archive `trainer.pt`/`holdout.npz` by symlink, `<pinned>`. Result: `startup_source=checkpoint step=187763 tensors=494 equal=494 missing=0 skipped=0 unexpected=0 opt=True sched=True zclip=True`, `_SqrtReleaseLRScheduler` with every position field, `replay_identity=unrecorded`, `pid_nodes=75000`, rc 0. |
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

**Extension build for the deploy (literal).** Build with the interpreter `train.sh` runs (`python3` =
`/usr/bin/python3`, Python 3.10), in the deploy checkout, never in `<live>`, whose `.so` files are pinned by
sha256 by other runtimes. Never copy `.so` files in from anywhere.
```bash
bash <<'EOF'
set -euo pipefail
DEPLOY=/home/josh/projects/chess-worktrees/deploy-main
cd "$DEPLOY"
[ "$(pwd -P)" != /home/josh/projects/chess ] || { echo "REFUSE: this is the live checkout" >&2; exit 2; }
case "$(git rev-parse --abbrev-ref HEAD)" in ops/live-*) echo "REFUSE: this is a live branch" >&2; exit 2 ;; esac
python3 scripts/build_production_extensions.py
PYTHONPATH=. python3 scripts/check_c_extensions_fresh.py --min-gcc-major 15 --require-production-recipe --check-symbols
ls chess_anti_engine/*/*.cpython-310-x86_64-linux-gnu.so.build-record.json | wc -l
EOF
```
- **Expected output on main today:** the build log, then `C extensions are present and up to date.` (exit 0),
  then `6`, one build record per extension. Verified in the audit worktree at `a7146ec4b`.
- **What depends on #1678** (stale-build guard follow-up, open and in review):
  - On main today, the launch gate compares mtimes only, plus symbols, ABI and the production recipe. It
    does not read build records, so a copied `.so` passes it. The record check runs only in pytest's
    `conftest.py` (#1658) and the UCI selfcheck.
  - Once #1678 merges, the same gate (`train.sh start`/`restart`, `graceful_restart.py`) also compares each
    `.so` with its `<ext>.so.build-record.json`. It refuses on a missing record, changed sources, a `.so`
    replaced after its build, or a sanitizer or `-O0`/`-Og` build (through `CC`, `CFLAGS`, `LDFLAGS` or
    `CAE_EXT_SANITIZE`). In a live checkout (its path or an `ops/live-*` branch) it says "do NOT rebuild
    here".
  - Consequences:
    - the deploy checkout must carry the records the build above writes;
    - merging main (with #1678) into an `ops/live-*` checkout, whose `.so` files have no records, would
      block every launch from it.
  - The rollback runs live code from `<live>`. Its own gate does not read records, so it is unaffected
    either way.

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
1. **Weights restored** from `<archive>` (decision A) **by copy, not symlink**. Copy `trainer.pt` and
   `holdout.npz` into `checkpoint_000727/` and record their sha256 against the archive files (`sha256sum`
   on both sides). A symlink into `/mnt/e` would make the freeze copy a link, not the bytes, so the freeze
   below refuses one.
   - Then **freeze the rollback**, with training stopped. This covers the checkpoint and the whole tune
     dir (`ckpt/`, `best/`, `experiment_state-*.json`, `tuner.pkl`), the 807-shard replay dir, the server
     state, and the **listing** of the per-PID harvest files.
   - The freeze also writes `MANIFEST.replay_counts`: the shard count and the row count of the trial's
     shard dir (`replay/<trial>/replay_shards`, `_trial_replay_shard_dir`). It uses the same functions
     the buffer uses to open it (`iter_shard_paths`, `shard_positions`), imported read-only from the
     live checkout with `PYTHONDONTWRITEBYTECODE=1`. Gate 1 compares against this file, never against
     a literal.
   - The freeze refuses if those rows exceed `replay_window_max` (1,500,000 in the live and pinned yaml).
     More than one window means the resumed buffer would **delete** the oldest shards when it opens
     (`_enforce_window` in `_scan_existing_shards`), and gate 1's counts could not match. That is an
     owner decision, not something to run through. Today: 1,499,386 rows.
   - The harvest files: workers write `blindspot_live.p<PID>.txt`, `blindspot_live.severe.p<PID>.txt`
     and `blindspot_live.games.p<PID>.jsonl` (`selfplay/blindspot_harvest.py:278-289`). The live dir
     held 1,417 of them (about 385 MB) on 2026-12-03, and no `blindspot_live.txt`.
     - Each file is appended only by the PID in its name, and every one of those processes is dead, so a
       file's name plus size plus mtime detects any change. The bytes are not copied.
     - The abort moves aside every `blindspot_live*` file whose `name size mtime` line is not in the
       frozen listing.
     - A frozen file appended by a reused PID cannot be restored without its bytes. The abort then prints
       `FAIL` and names the moved copy, which holds the frozen bytes as its prefix.
   - The freeze writes one manifest **file** per dir (path, type, size, mtime and link target per entry;
     directories by path only, since `rsync` here does not keep directory mtimes). It also writes the
     harvest listing, a **sha256 of every `checkpoint_000727` file**, and a `MANIFEST.sha256` over all of
     them. Record the printed hashes in the experiment record.
   - **File checks are size plus mtime (nanoseconds), not content hashes, except for the checkpoint.**
     - That is enough for the tune, replay and server dirs, because every writer in this loop creates,
       appends or rewrites files through ordinary writes, which move the mtime, and `rsync -a` copies
       mtimes exactly.
     - A same-size, same-mtime byte change (bit rot, or a deliberate `touch -d`) is the case it cannot
       see. That matters only for the rollback source itself, so the checkpoint the rollback restores is
       hashed and verified by every block that copies from the freeze.
     - Hashing the 3+ GB replay on every abort would cost minutes for a case no writer here produces.
   - **Expect minutes, not seconds.** On 2026-12-03 the live replay dir held 5,321,765 entries and the
     server dir 4,960,341 (mostly zarr chunks). A read-only listing of all three dirs took several
     minutes, so the freeze, copy and aborts each take that long or more, and the `rsync` copies longer.
   - Every later block checks against these files, never against a shell variable.
   - Every block below is self-contained. Each runs in its own `bash`, sets its paths from literals at the
     top, runs under `set -euo pipefail`, refuses on a missing or empty dir, and prints its `OK` line only
     after the comparison it names has run and passed. Paste a block whole.
     ```bash
     bash <<'EOF'
     set -euo pipefail
     LIVE_RUN=/home/josh/projects/chess/runs/pbt2_small
     HDIR=/home/josh/projects/chess/data/harvest
     FROZEN=/home/josh/chess-artifacts/rollback/live_727
     LIVE_CHECKOUT=/home/josh/projects/chess
     refuse() { echo "REFUSE: $*" >&2; exit 2; }
     ROOTS="/home/josh/projects/chess/runs/pbt2_small/server /home/josh/chess-artifacts/runs/pbt2_small_resume/server"
     PORT=45453
     PIDFILE=/tmp/chess_training.pid
     SELF=" $$ "; q=$$   # this shell and its ancestors are never "of this run"
     while [ "$q" -gt 1 ]; do q=$(sed 's/.*) //' "/proc/$q/stat" | cut -d' ' -f2); SELF="$SELF$q "; done
     own_pids() {  # this run's processes: the driver (pid file); server, broker and workers (their argv names a server root); train.sh's observers
       if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then cat "$PIDFILE"; fi
       for d in /proc/[0-9]*; do
         case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
         a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
         hit=0
         for r in $ROOTS; do case "$a" in *"$r"*) hit=1 ;; esac; done
         case "$a" in *scripts/watchdog_loop.sh*|*scripts/monitor_fen.sh*|*scripts/ratchet_loop.sh*|*scripts/recover_stall.sh*|*"scripts/train.sh start"*|*"scripts/train.sh restart"*|*"scripts/train.sh salvage-restart"*) hit=1 ;; esac
         if [ "$hit" = 1 ]; then echo "${d#/proc/}"; fi
       done | sort -u
     }
     ray_pids() {  # Ray (host-wide: train.sh's own stop treats Ray the same way)
       for d in /proc/[0-9]*; do
         case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
         a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
         case "$a" in "ray::"*|*/raylet*|*" raylet "*) echo "${d#/proc/}" ;; esac
       done | sort -u
     }
     require_stopped() {
       P="$(own_pids) $(ray_pids)"
       if [ -n "$(echo $P)" ] || [ -n "$(ss -Hltn "( sport = :$PORT )")" ]; then
         for p in $P; do echo "  alive: $p $(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | cut -c1-150)" >&2; done
         [ -z "$(ss -Hltn "( sport = :$PORT )")" ] || echo "  port $PORT is still bound" >&2
         refuse "processes of this run are alive; run the stop block first"
       fi
     }
     listing() {  # sorted path, type, size, mtime, link target (dirs: path only)
       [ -d "$1" ] && [ -n "$(ls -A "$1")" ] || refuse "missing or empty dir: $1"
       (cd "$1" && find . \( -type d -printf '%P d\n' \) -o -printf '%P %y %s %T@ %l\n' | LC_ALL=C sort)
     }
     hlisting() {  # per-PID harvest files (name size mtime); an empty listing is allowed
       [ -d "$HDIR" ] || refuse "missing dir: $HDIR"
       find "$HDIR" -maxdepth 1 -type f -name 'blindspot_live*' -printf '%f %s %T@\n' | LC_ALL=C sort
     }
     require_stopped
     [ ! -e "$FROZEN" ] || refuse "$FROZEN already exists; a freeze is never overwritten"
     for d in tune replay server; do listing "$LIVE_RUN/$d" > /dev/null; done
     hlisting > /dev/null
     CK=$(find "$LIVE_RUN/tune" -maxdepth 2 -type d -name checkpoint_000727 | head -1)
     [ -n "$CK" ] || refuse "no checkpoint_000727 under $LIVE_RUN/tune"
     for f in trainer.pt holdout.npz; do
       [ -f "$CK/$f" ] && [ ! -L "$CK/$f" ] || refuse "$CK/$f must be a regular file (restore by copy, not symlink)"
     done
     mkdir -p "$FROZEN"
     rsync -a "$LIVE_RUN/tune" "$LIVE_RUN/replay" "$LIVE_RUN/server" "$FROZEN/"
     for d in tune replay server; do
       listing "$LIVE_RUN/$d" > "$FROZEN/MANIFEST.$d"
       listing "$FROZEN/$d" | cmp -s - "$FROZEN/MANIFEST.$d" || { echo "FAIL: the copy of $d differs" >&2; exit 1; }
     done
     hlisting > "$FROZEN/MANIFEST.harvest"
     (cd "$LIVE_RUN/tune" && sha256sum "${CK#"$LIVE_RUN/tune/"}"/*) > "$FROZEN/MANIFEST.ckpt727"
     (cd "$FROZEN/tune" && sha256sum -c --quiet "$FROZEN/MANIFEST.ckpt727") || { echo "FAIL: frozen checkpoint_000727 bytes differ" >&2; exit 1; }
     T=$(basename "$(dirname "$CK")")   # the trial's shard dir: replay/<trial>/replay_shards (_trial_replay_shard_dir)
     (cd / && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$LIVE_CHECKOUT" python3 - "$FROZEN/replay/$T/replay_shards" "$T") > "$FROZEN/MANIFEST.replay_counts" <<'PY'
     import sys
     from chess_anti_engine.replay.shard import iter_shard_paths, shard_positions
     paths = iter_shard_paths(sys.argv[1])  # what DiskReplayBuffer._scan_existing_shards opens
     print(f"trial={sys.argv[2]} len(buf)={sum(shard_positions(p) for p in paths)} tracked_shards={len(paths)}")
     PY
     grep -q ' tracked_shards=[1-9]' "$FROZEN/MANIFEST.replay_counts" || { echo "FAIL: no replay shards for $T in the freeze" >&2; exit 1; }
     ROWS=$(grep -o 'len(buf)=[0-9]*' "$FROZEN/MANIFEST.replay_counts" | cut -d= -f2)
     [ "$ROWS" -le 1500000 ] || { echo "FAIL: the frozen replay holds $ROWS rows, more than replay_window_max 1500000: the resumed buffer would delete the oldest shards at open and gate 1 would abort; ask the owner" >&2; exit 1; }
     cat "$FROZEN/MANIFEST.replay_counts"
     sha256sum "$FROZEN"/MANIFEST.tune "$FROZEN"/MANIFEST.replay "$FROZEN"/MANIFEST.server \
       "$FROZEN"/MANIFEST.harvest "$FROZEN"/MANIFEST.ckpt727 "$FROZEN"/MANIFEST.replay_counts > "$FROZEN/MANIFEST.sha256"
     cat "$FROZEN/MANIFEST.sha256"
     echo "FREEZE OK: $FROZEN"
     EOF
     ```
   - A rollback relaunches live code from this **frozen original**, never from a tree main has resumed.
     Main's saved trial config carries `syzygy_outcome_mode`, which live code does not know.
2. **The deploy checkout at main ≥ `8e0808309` (#1685 merged there), for BOTH decisions (copy and in
   place).** Check: `git -C <deploy> merge-base --is-ancestor 8e0808309 HEAD`. Ray's saved trial
   config freezes four values of the launch that created the trial, and the yaml cannot reach them:
   - `_yaml_config_path` = `<live>/configs/pbt2_small.yaml`. **The trial re-reads the yaml at that path at
     startup and every iteration (`trainable.py:913`). `TRAIN_CONFIG` reaches only the driver.**
     - Without #1685, the deploy copy's repointed paths and any later edit to it (window 2's `rule50_v1`)
       are ignored by the trial, in place as well as for a copy.
     - The `theoretical_wdl` pin takes effect at the first restart **only by accident**: the resume patch
       injects the key because the saved config lacks it.
     - The only file whose edits would take effect is `<live>/configs/pbt2_small.yaml`, the yaml live code
       reads. Live code refuses `syzygy_outcome_mode` (§1), and the Codex runtimes pin that tree. So there
       is no safe way to run the checklist without #1685.
   - `distributed_server_root` (`<live>/runs/pbt2_small/server`), `distributed_worker_password_file` and
     `distributed_server_url`. On a resume the driver starts the server at the new root, but the trial keeps
     the old one and builds its inbox and publish dirs from it (`trainable.py:1082-1088`). Workers upload to
     the new server while the trial ingests and publishes in `<live>`.
   - #1685 makes all of them follow this launch, with one WARNING per changed key. Proof: a real
     `Tuner.restore` from a copied dir on Ray 2.53 and 2.58. The restored trial's per-iteration yaml read
     moves from the old file's value to the new file's. The audit table of every path, URL and port key in
     the live run's saved config is in #1685's body.
   - #1685 also makes the trial print `[trial] yaml: re-read every iteration from <path>`. Gate 1 requires
     that path to be the deploy copy.
   - **Correction:** the round-2 confirmation of the path table below was wrong for the yaml path. The
     probe passed the deploy yaml to the startup reload explicitly, which masked the frozen
     `_yaml_config_path`. With #1685 the table holds as written. Without it, every yaml-key row follows
     the **live** yaml, not the deploy copy.
   - **Which file the operator edits:**
     - always the deploy copy `PINNED` (`/home/josh/projects/chess-worktrees/deploy-main/configs/pbt2_small_live_pinned.yaml`);
     - for decision A and B alike;
     - for window 1 (the pin) and window 2 (`rule50_v1`, then a restart);
     - never `<live>/configs/pbt2_small.yaml`.
   - **Proof of which file the trial read, at every restart:**
     - the `[trial] yaml:` line (gate 1);
     - the realized value: the first new shard's `ShardMeta.syzygy_outcome_mode`, and
       `startup_source=checkpoint` in the first result row.
   - Editing the copied `experiment_state-*.json` by hand is not offered as a workaround.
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
| `_yaml_config_path` (not a yaml key: `run.py` records `--config`) | `<live>/configs/pbt2_small.yaml` | trial: re-reads this yaml at startup and every iteration (`trainable.py:913`); every yaml-key row below comes from it. | Follows `TRAIN_CONFIG` **only with #1685** (blocker 2), in place too. Proof: the `[trial] yaml:` line in gate 1. |
| `work_dir` | `runs/pbt2_small` (relative to the cwd) | `run.py`: Ray experiment path `<work_dir>/tune`. `train.sh`'s `TRAIN_WORK_DIR` only drives its auto-resume test; `run.py` does not read it. | **Must be the copy's absolute path.** **In place it must also be made absolute** (`/home/josh/projects/chess/runs/pbt2_small`): relative, it resolves under the deploy checkout. This is the one path that cannot stay as it is in either case. If it is wrong, `--resume` finds no state and starts a FRESH trial (see the launch gate below; #1685 turns that into a refusal). |
| `distributed_server_root_override` | `<live>/runs/pbt2_small/server` | driver (launch-fixed): the server root, the password file and `server.log`. Its derived key is frozen in the trial (blocker 2). | Repoint to the copy's server dir. With the code fix, the trial follows; without it, it does not. |
| `tune_replay_root_override` | `<live>/runs/pbt2_small/replay` | trial (`replay_exchange.py`): replay shards are written and trimmed here. | Repoint to the copy's replay dir. The trial re-reads it at startup. The #1653/#1664/#1671 replay check then compares against the recorded identity (`unrecorded` for 727). |
| `distributed_worker_shared_cache_dir` | `<live>/runs/pbt2_small/server/worker_cache` | workers and server: cache files written. | Repoint to the copy. Left as it is, workers write into `<live>`. |
| `blindspot_harvest_out_path` | `<live>/data/harvest/blindspot_live.txt` | workers (published in the manifest). Each worker process writes per-PID files next to it (`.p<PID>.txt`, `.severe.p<PID>.txt`, `.games.p<PID>.jsonl`; `selfplay/blindspot_harvest.py:278-289`). The configured name itself is never written. | Repoint to a file under `chess-artifacts/`. Left as it is, workers add per-PID files to `<live>/data/harvest`. |
| `bootstrap_checkpoint` | `<live>/scratchpad/scaleup/…/boot_snap_recheck_0711_0404.pt` | trial, **fresh start only** (startup-only key). It is read, and missing is only a WARNING. | Inert on a checkpoint resume. It matters only when the resume is missed. |
| `salvage_seed_pool_dir` | `<live>/data/salvage/bt4heads_iter100_20260815` | trial, **fresh start only**: full trainer state and PID. | Inert on a checkpoint resume. **This is what a missed resume silently starts from.** |

Read-only inputs (`stockfish_path`, opening books, the FEN list, Syzygy, era probes) may stay pointing at
`<live>`.

**Launch, then a hard GO/abort gate** (owner's go, GPU free, no other `train.sh` live).

The run directory being resumed is `/home/josh/chess-artifacts/runs/pbt2_small_resume` under decision B
(after #1685), or `/home/josh/projects/chess/runs/pbt2_small` in place. The deploy checkout is
`/home/josh/projects/chess-worktrees/deploy-main`, with the pinned yaml at
`configs/pbt2_small_live_pinned.yaml` in it. Edit
the variable lines at the top of a block, and only those, if you use other paths.

1. **Copy (decision B only, after #1685).** It refuses if the freeze no longer matches its manifests or
   the copy already exists.
   ```bash
   bash <<'EOF'
   set -euo pipefail
   FROZEN=/home/josh/chess-artifacts/rollback/live_727
   COPY=/home/josh/chess-artifacts/runs/pbt2_small_resume
   refuse() { echo "REFUSE: $*" >&2; exit 2; }
   listing() {
     [ -d "$1" ] && [ -n "$(ls -A "$1")" ] || refuse "missing or empty dir: $1"
     (cd "$1" && find . \( -type d -printf '%P d\n' \) -o -printf '%P %y %s %T@ %l\n' | LC_ALL=C sort)
   }
   [ -s "$FROZEN/MANIFEST.sha256" ] || refuse "no freeze at $FROZEN"
   sha256sum -c --quiet "$FROZEN/MANIFEST.sha256" || refuse "the freeze manifests changed"
   for d in tune replay server; do
     listing "$FROZEN/$d" | cmp -s - "$FROZEN/MANIFEST.$d" || refuse "the frozen $d no longer matches its manifest"
   done
   (cd "$FROZEN/tune" && sha256sum -c --quiet "$FROZEN/MANIFEST.ckpt727") || refuse "the frozen checkpoint_000727 bytes changed"
   [ ! -e "$COPY" ] || refuse "$COPY already exists; move it aside first"
   mkdir -p "$COPY"
   rsync -a "$FROZEN/tune" "$FROZEN/replay" "$FROZEN/server" "$COPY/"
   for d in tune replay server; do
     listing "$COPY/$d" | cmp -s - "$FROZEN/MANIFEST.$d" || { echo "FAIL: $COPY/$d differs" >&2; exit 1; }
   done
   (cd "$COPY/tune" && sha256sum -c --quiet "$FROZEN/MANIFEST.ckpt727") || { echo "FAIL: copied checkpoint_000727 bytes differ" >&2; exit 1; }
   echo "COPY OK: $COPY matches the freeze"
   EOF
   ```
2. **Launch and gate 1.**
   - **Sentinels first (both decisions).** The live checkout disables two observer behaviours with
     marker files. They are gitignored, so a fresh deploy checkout does not have them. Without them, on
     main `train.sh start` would start `ratchet_loop.sh` (`train.sh:224-231`). Past `MIN_ITER=5`
     (`ratchet_loop.sh:70`) it pauses training for arenas through `pause_window.sh`. The owner made the
     ratchet manual-only (the marker's own text: "Disabled 2026-08-10 by Josh's decision"), and arenas
     beside training have OOMed the run before.
   - **Every marker that disables or pauses an observer or loop.** I searched `train.sh`, the three
     observer scripts and all of `scripts/` on main for `-f`/`-e` tests of dotfiles and of
     `*_disabled`, `PAUSE`, `STOP` and intentional-stop markers:

     | Marker (relative to the checkout unless absolute) | Read by, on main | Effect | In the live checkout today (`ls -a`, read only) |
     |---|---|---|---|
     | `.ratchet_disabled` | `train.sh:224` `start_observers` | `ratchet_loop.sh` is not started | present (Aug 10) |
     | `.monitor_fen_disabled` | `monitor_fen.sh:90` (it `cd`s to its checkout, `:21`) | the loop sleeps; no flywheel GPU work, no yaml repointing | present (Aug 12) |
     | `scratchpad/live_read/monitor/auto_feed_disabled` | `monitor_fen.sh:70,201,206` | no auto-feed of staged seeds | present (Jul 24) |
     | `/tmp/chess_training.intentional_stop` | `train.sh:29` (written by `stop`, removed by `start`), `watchdog_loop.sh:73`, `intentional_stop_guard.sh:54` | holds the watchdog's auto-restart | absent; host-wide, not per checkout |
     | `<work_dir>/tune/pause.txt`, `<work_dir>/tune/train_trial_*/pause.txt` | `train.sh` `clear_pause_markers`, `pause_window.sh` | pause window | cleared by `start`; lives in the run dir, so it follows `RUN` |

     - Main reads all of them under the **same names and locations** as the live code, so a copied
       marker takes effect and is not silently ignored.
     - The first three are per checkout and must be copied. The block below copies them by default.
     - **Re-enabling the ratchet or the FEN monitor is an owner decision.** The ratchet is manual-only
       by the owner's standing instruction; run it by hand with `bash scripts/daily_gate_ratchet.sh`.
     ```bash
   bash <<'EOF'
   set -euo pipefail
   LIVE_CHECKOUT=/home/josh/projects/chess
   DEPLOY=/home/josh/projects/chess-worktrees/deploy-main
   SENTINELS=".ratchet_disabled .monitor_fen_disabled scratchpad/live_read/monitor/auto_feed_disabled"
   refuse() { echo "REFUSE: $*" >&2; exit 2; }
   [ "$(cd "$DEPLOY" && pwd -P)" != "$(cd "$LIVE_CHECKOUT" && pwd -P)" ] || refuse "DEPLOY is the live checkout"
   for f in $SENTINELS; do
     [ -f "$LIVE_CHECKOUT/$f" ] || refuse "$LIVE_CHECKOUT/$f is missing: the live state changed; ask the owner before deploying"
     if [ -f "$DEPLOY/$f" ]; then echo "present: $DEPLOY/$f"; continue; fi
     mkdir -p "$(dirname "$DEPLOY/$f")"
     cp -p "$LIVE_CHECKOUT/$f" "$DEPLOY/$f"
     echo "copied:  $DEPLOY/$f"
   done
   echo "SENTINELS OK: the ratchet stays off, monitor_fen idles, auto-feed stays off in $DEPLOY"
   EOF
     ```
   - **Why gate 1 is the log line, not the result row.** The first result row is written only with the
     first checkpoint, at the end of iteration 1 (`trainable.py:1373`), so a gate that waits for the row
     fires after a wrong start has written state. The trial prints its startup source while it opens
     the buffer, before iteration 1's selfplay (`trainable_init.py:1396`; Ray prefixes the line with
     `(train_trial pid=…)`).
   - **What the block does.**
     - It refuses unless the run dir holds `experiment_state-*.json` and the pinned yaml contains exactly
       `work_dir: <that dir>`.
     - It refuses while anything of this run, or any observer, is alive. A surviving observer would make
       `train.sh start` skip starting its own (`start_observers`, `train.sh:207-231`), leaving the old one
       bound to another checkout's environment.
     - It moves the old `/tmp/chess_training.log` aside to a dated name. `train.sh` truncates the log only
       when it launches (`train.sh:194`, `> "$LOG"`; the path is set at `train.sh:27`). If `start()`
       refuses first (already running, `train.sh:130-132`; the extension check, `train.sh:157`), the old
       log stays, and last August's `startup_source=checkpoint` line would match.
     - It launches. It proves the launch by a `/tmp/chess_training.pid` newer than a stamp taken just
       before.
     - It then waits for the line. If the driver PID exits first, or after `WAIT_S`, it aborts with a
       non-zero exit.
       - A `NothingToResumeError` (#1685) ends up here as "driver exited before the startup line":
         `train.sh start` backgrounds the launch, so `train.sh` itself still exits 0 (#1690 moves that check
         into `train.sh`).
     - It refuses before launching unless all three sentinels exist in the deploy checkout.
     - It requires `[trial] yaml: re-read every iteration from $PINNED`.
     - **It requires the ratchet off and the FEN monitor idle.** `train.sh`'s own output must say
       `ratchet_loop DISABLED by .ratchet_disabled`, and no `scripts/ratchet_loop.sh` process may exist.
       `monitor_fen.sh` is always started (`train.sh:211-215`) but idles while `.monitor_fen_disabled`
       is in its cwd, so the block requires that file in the cwd of every running `monitor_fen.sh`.
       - Later observation: `<deploy>/scratchpad/live_read/monitor/monitor.log` gains no `[monitor ...]`
         line after the first checkpoint.
     - **It requires this run's Ray in the driver's session (hard GO/abort).** Nobody has verified that
       real Ray daemons stay in the driver's session, and the stop block depends on it. The block prints
       `ps -o pid,sid,cmd -s $PID` and aborts unless a `raylet` or `gcs_server` is in that session. This
       is the read-only command that settles the question at the first live start.
     - **It requires the opened replay to equal the freeze (hard GO/abort).** It parses `len(buf)=` and
       `tracked_shards=` from the same `[trial] buffer init:` line (`trainable_init.py:1396-1398`:
       `len(buf)` is the positions in the tracked shards, `tracked_shards` is `len(buf._shard_paths)`).
       It compares them with `MANIFEST.replay_counts` and aborts on any difference.
       - Main's replay-identity guard is `unrecorded` for checkpoint 727, so without this check a wrong
         `tune_replay_root_override` would open a short or empty buffer silently.
       - Worked example: the last live start logged `len(buf)=1498462 ... tracked_shards=809`. The same
         read on the live shard dir today, read-only with main's code, gives 807 shards and 1,499,386
         rows, because the run kept trimming and appending after that start. The gate compares only
         against the counts written at freeze time.
       - Equality is the right test: the buffer opens a durable resume at `replay_window_max` (1.5M), so
         it trims nothing at open while the frozen dir holds less than that (1,499,386 today). If a
         legitimate trim ever makes the counts differ, the gate aborts, which is safe; read the
         `[disk_buf]` lines before deciding.
     - It requires every observer `train.sh` started to have its cwd in the deploy checkout and
       `TRAIN_WORK_DIR=$RUN` in its environment. `train_watchdog.py` reads that variable
       (`scripts/train_watchdog.py:72`).
   - `startup_source` can be `fresh`, `checkpoint`, `checkpoint_model_only`, `salvage`,
     `exploit_restore` or `exploit_restore_model_only` (`trial_config.py`, `StartupSource`). **Only
     `checkpoint` is GO. Every other value aborts at once (step 4).**
   ```bash
   bash <<'EOF'
   set -euo pipefail
   DEPLOY=/home/josh/projects/chess-worktrees/deploy-main
   RUN=/home/josh/chess-artifacts/runs/pbt2_small_resume   # in place: /home/josh/projects/chess/runs/pbt2_small
   PINNED=/home/josh/projects/chess-worktrees/deploy-main/configs/pbt2_small_live_pinned.yaml
   FROZEN=/home/josh/chess-artifacts/rollback/live_727
   LOG=/tmp/chess_training.log
   SENTINELS=".ratchet_disabled .monitor_fen_disabled scratchpad/live_read/monitor/auto_feed_disabled"
   WAIT_S=3600
   refuse() { echo "REFUSE: $*" >&2; exit 2; }
   ROOTS="/home/josh/projects/chess/runs/pbt2_small/server /home/josh/chess-artifacts/runs/pbt2_small_resume/server"
   PORT=45453
   PIDFILE=/tmp/chess_training.pid
   SELF=" $$ "; q=$$   # this shell and its ancestors are never "of this run"
   while [ "$q" -gt 1 ]; do q=$(sed 's/.*) //' "/proc/$q/stat" | cut -d' ' -f2); SELF="$SELF$q "; done
   own_pids() {  # this run's processes: the driver (pid file); server, broker and workers (their argv names a server root); train.sh's observers
     if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then cat "$PIDFILE"; fi
     for d in /proc/[0-9]*; do
       case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
       a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
       hit=0
       for r in $ROOTS; do case "$a" in *"$r"*) hit=1 ;; esac; done
       case "$a" in *scripts/watchdog_loop.sh*|*scripts/monitor_fen.sh*|*scripts/ratchet_loop.sh*|*scripts/recover_stall.sh*|*"scripts/train.sh start"*|*"scripts/train.sh restart"*|*"scripts/train.sh salvage-restart"*) hit=1 ;; esac
       if [ "$hit" = 1 ]; then echo "${d#/proc/}"; fi
     done | sort -u
   }
   ray_pids() {  # Ray (host-wide: train.sh's own stop treats Ray the same way)
     for d in /proc/[0-9]*; do
       case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
       a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
       case "$a" in "ray::"*|*/raylet*|*" raylet "*) echo "${d#/proc/}" ;; esac
     done | sort -u
   }
   require_stopped() {
     P="$(own_pids) $(ray_pids)"
     if [ -n "$(echo $P)" ] || [ -n "$(ss -Hltn "( sport = :$PORT )")" ]; then
       for p in $P; do echo "  alive: $p $(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | cut -c1-150)" >&2; done
       [ -z "$(ss -Hltn "( sport = :$PORT )")" ] || echo "  port $PORT is still bound" >&2
       refuse "processes of this run are alive; run the stop block first"
     fi
   }
   ls "$RUN"/tune/experiment_state-*.json > /dev/null 2>&1 || refuse "no experiment_state-*.json under $RUN/tune"
   grep -qx "work_dir: $RUN" "$PINNED" || refuse "$PINNED must contain the line: work_dir: $RUN"
   (cd / && sha256sum -c --quiet "$FROZEN/MANIFEST.sha256") || refuse "the freeze manifests changed"
   FROZEN_COUNTS=$(grep -o 'len(buf)=[0-9]* tracked_shards=[0-9]*' "$FROZEN/MANIFEST.replay_counts") || refuse "no replay counts in the freeze"
   for f in $SENTINELS; do [ -f "$DEPLOY/$f" ] || refuse "$DEPLOY/$f is missing: run the sentinel block first"; done
   require_stopped   # also refuses a surviving observer: train.sh start would keep it bound to the old run
   if [ -e "$LOG" ]; then mv "$LOG" "$LOG.pre_$(date +%Y%m%dT%H%M%S)"; fi   # never match an old launch's line
   STAMP=$(mktemp); sleep 1
   cd "$DEPLOY"
   OUT=$(mktemp)
   TRAIN_WORK_DIR="$RUN" TRAIN_CONFIG="$PINNED" ./scripts/train.sh start --resume > "$OUT" 2>&1 || { cat "$OUT"; refuse "train.sh start refused"; }
   cat "$OUT"
   [ -s "$PIDFILE" ] && [ "$PIDFILE" -nt "$STAMP" ] || refuse "train.sh wrote no new $PIDFILE: nothing launched"
   PID=$(cat "$PIDFILE"); END=$(( $(date +%s) + WAIT_S ))
   while :; do
     LINE=$(grep -m1 '\[trial\] buffer init: startup_source=' "$LOG" 2> /dev/null || true)
     [ -n "$LINE" ] && break
     kill -0 "$PID" 2> /dev/null || { echo "GATE 1 ABORT: driver $PID exited before the startup line" >&2; exit 1; }
     [ "$(date +%s)" -lt "$END" ] || { echo "GATE 1 ABORT: no startup line after ${WAIT_S}s" >&2; exit 1; }
     sleep 10
   done
   echo "$LINE"
   YLINE=$(grep -m1 '\[trial\] yaml: re-read every iteration from ' "$LOG" || true)
   echo "${YLINE:-no [trial] yaml line}"
   case "$YLINE" in
     *"re-read every iteration from $PINNED") ;;
     *) echo "GATE 1 ABORT: the trial does not re-read $PINNED (deploy checkout without #1685?)" >&2; exit 1 ;;
   esac
   for p in $(own_pids); do   # observers train.sh started: bound to this checkout and this run
     case "$(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline")" in *scripts/*_loop.sh*|*scripts/monitor_fen.sh*)
       [ "$(readlink "/proc/$p/cwd")" = "$DEPLOY" ] && tr '\0' '\n' < "/proc/$p/environ" | grep -qx "TRAIN_WORK_DIR=$RUN" \
         || { echo "GATE 1 ABORT: observer $p is not bound to $DEPLOY and TRAIN_WORK_DIR=$RUN" >&2; exit 1; } ;;
     esac
   done
   GOT="$(echo "$LINE" | grep -o 'len(buf)=[0-9]*') $(echo "$LINE" | grep -o 'tracked_shards=[0-9]*')"
   [ "$GOT" = "$FROZEN_COUNTS" ] || { echo "GATE 1 ABORT: opened replay [$GOT] != frozen [$FROZEN_COUNTS] (wrong replay root?); stop and run the abort block now" >&2; exit 1; }
   grep -q '^ratchet_loop DISABLED by .ratchet_disabled' "$OUT" || { echo "GATE 1 ABORT: train.sh did not report the ratchet disabled" >&2; exit 1; }
   for p in $(own_pids); do
     case "$(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline")" in
       *scripts/ratchet_loop.sh*) echo "GATE 1 ABORT: ratchet_loop is running (PID $p)" >&2; exit 1 ;;
       *scripts/monitor_fen.sh*) [ -f "$(readlink "/proc/$p/cwd")/.monitor_fen_disabled" ] \
         || { echo "GATE 1 ABORT: monitor_fen $p runs without .monitor_fen_disabled in its cwd" >&2; exit 1; } ;;
     esac
   done
   echo "driver session $PID (ps -o pid,sid,cmd -s $PID, first lines):"; ps -o pid,sid,cmd -s "$PID" | head -8
   ps -o cmd= -s "$PID" | grep -qE 'raylet|gcs_server' \
     || { echo "GATE 1 ABORT: no raylet/gcs_server in the driver's session $PID: the stop block could not reach this run's Ray" >&2; exit 1; }
   case "$LINE" in
     *"startup_source=checkpoint "*) echo "GATE 1 GO (driver PID $PID; replay $GOT as frozen)" ;;
     *) echo "GATE 1 ABORT: startup source is not checkpoint; stop and run the abort block now" >&2; exit 1 ;;
   esac
   EOF
   ```
3. **Gate 2: the first result row** (end of iteration 1). It must show **all** of:
   - `startup_source: checkpoint`;
   - trainer step **187763** plus that iteration's steps; never fewer and never a fresh count;
   - PID nodes 75000.

   Also check:
   - `/proc/<pid>/maps` of the driver and trial shows `.so` files from the deploy checkout;
   - the first iteration ingests rows (`pos_added > 0` in the trial's status CSV);
   - under decision B, nothing under `/home/josh/projects/chess/runs/pbt2_small/server` or
     `/home/josh/projects/chess/data/harvest` changed mtime.
4. **Abort.** First stop everything of this run with the stop block below (an owner step). Then restore.
   - **Why `train.sh stop` alone is not enough.** It returns `Not running` as soon as the driver PID is
     gone (`train.sh:234-237`), and skips the worker drain, `ray stop` and the orphan pass
     (`train.sh:233-470`).
   - The server and broker are started with plain `subprocess.Popen` and no parent-death signal, and the
     workers are grandchildren of the Ray trial actor. All of them can outlive a driver killed by OOM or
     SIGKILL, keep writing into the tree being restored, and hold port 45453.
   - The observers (`watchdog_loop.sh`, `monitor_fen.sh`, `ratchet_loop.sh`) are never stopped by `stop()`.
     The watchdog can auto-recover, which means relaunching.
   - **What every freeze, restore and launch block checks.** It refuses (`require_stopped`, naming each
     PID and its command line) while any of these exist:
     - the PID in `/tmp/chess_training.pid`;
     - any process whose argv names this run's server root. The server and broker carry
       `--server-root`; workers carry `--password-file` and `--shared-cache-dir` under it.
     - a `train.sh` observer;
     - a Ray process;
     - a listener on port 45453.
   - **Refusing is broad; signalling is narrow.** The liveness check above matches any command line that
     merely *mentions* a server root, an observer script, `scripts/recover_stall.sh` or
     `scripts/train.sh start|restart|salvage-restart`, plus Ray host-wide. Refusing too often is
     safe: close the editor or `tail`, or wait for the other Ray job. **Signals use narrower rules**, so the
     stop block never touches a stray shell, an editor, a `grep`, an agent's waiter or another Ray job.
   - **The stop block** (an owner step) does **not** call `train.sh stop`, whose `pkill -9 -f 'ray::'` and
     `'raylet'` (`train.sh:438-439`) and bare `ray stop` (`:436`) are host-wide. #1690 fixes that code. The
     block sends TERM to exactly:
     - every process in the **driver's session**: `train.sh` starts the driver with `setsid`, and the
       server, broker, workers and the Ray processes it spawns inherit that session. The session id is the
       PID in `/tmp/chess_training.pid`.
       - **The operator chooses which driver this stop is for:** `EXPECT=live` (before the deploy, the
         old deployment) or `EXPECT=deploy` (after it, including an abort), set at the top of the block.
         Before any signal, the block refuses if **any** driver of either identity is alive that the
         pid file does not name. So it cannot print `STOPPED` while a driver it did not name runs.
       - **Identity first.** That pid file is shared by every checkout's `train.sh` (`PIDFILE`,
         `train.sh:28`), so it can name another checkout's driver. While the PID is alive, nothing is
         signalled unless it is a `-m chess_anti_engine.run` driver whose parsed `--config` (resolved
         against its own cwd) and cwd match the `EXPECT` identity: `PINNED` with the deploy checkout
         (`deploy`), or `<live>/configs/pbt2_small.yaml` with `<live>` (`live`). Otherwise the block
         refuses and prints the PID, its identity, cwd, config and argv.
       - If the PID is dead, its session is signalled only when a member is a server, broker or worker
         naming this run's server root (parsed argv). A dead session holding only, say, a `raylet` is
         listed as "not provably this run's", never signalled, and the block fails.
       - `train.sh stop` itself has the same defect: it signals whatever PID the shared file names,
         with no identity check, so `train.sh stop` in checkout A can stop checkout B's run. #1690
         fixes that.
     - any process whose **parsed argv** has `-m chess_anti_engine.server.run_server`,
       `.inference` or `.worker` **and** an argument **value** (`--server-root`, `--password-file`,
       `--shared-cache-dir`) equal to, or under, this run's server root. This catches orphans that left
       the session.
     - `train.sh`'s observers, by **exact** argv (`bash scripts/watchdog_loop.sh` etc.) and cwd in the
       deploy or live checkout. Including the **live** checkout is intended: the old deployment's own
       observers must stop too. Observers of any other checkout never match.
   - **Recovery helpers, before anything else** (Codex P2 4779441890, reproduced by the reviewer).
     - The watchdog runs `bash scripts/recover_stall.sh` in the foreground (`watchdog_loop.sh:240`, the
       same line on live and main).
     - `recover_stall.sh` checks the intentional-stop marker once (main `:165`), waits up to ~5 min for
       the GPU, then runs `./scripts/train.sh start` (`:217`) without checking again.
     - So a stop that TERMs only the watchdog leaves the helper alive, and it relaunches training. The
       reviewer reproduced this: STOPPED rc=0, then a relaunch at 75 s.
     - These two are the only observer path that can start training. I searched main's
       `watchdog_loop.sh`, `monitor_fen.sh`, `ratchet_loop.sh`, `train_watchdog.py` and
       `recover_stall.sh` for `train.sh start|restart`, `chess_anti_engine.run` and spawned scripts.
       `ratchet_loop.sh` reaches `pause_window.sh`, which pauses and does not start.
   - **What the block now does, in order:**
     1. It touches `/tmp/chess_training.intentional_stop` first, as `train.sh stop` does
        (`train.sh:242`), so a recovery that has not yet passed its guard refuses (exit 7). `train.sh
        start` removes the marker (`train.sh:197`).
     2. It stops the observers **and** the recovery helpers, waiting up to 30 s, before any run process
        is signalled. Helpers are matched by exact argv and cwd in the deploy or live checkout:
        `bash scripts/recover_stall.sh …` and an in-flight `/bin/bash ./scripts/train.sh
        start|restart|salvage-restart`.
     3. Workers go next, given up to 90 s for their SIGTERM handler to suspend in-flight games (what
        `train.sh stop`'s drain does), then the rest of the target set.
   - The block prints `STOPPED` only when:
     - the target set is empty and port 45453 is free;
     - for `WATCH_S=30` s after that, no `chess_anti_engine.run` driver (of any checkout), observer or
       helper appeared.

     **Why 30 s:** with every helper of this deployment killed and the marker set, a new driver can
     only come from a `train.sh start` that was already past its own guard when the stop began, or from
     something no rule matches. A `start` reaches its backgrounded launch within its synchronous
     preamble (the extension check, a few seconds), so 30 s covers it with margin. A recovery from
     another checkout that is still in its GPU wait is not covered by the 30 s; the broad liveness
     check of the next block refuses on it.
   - Anything left is listed, to stop by hand by PID. No signal is sent by pattern, and Ray is never
     stopped host-wide. #1690 makes `recover_stall.sh` itself re-check the marker immediately before
     its `train.sh start`, and kill by session instead of `pkill -9 -f` host-wide.
   - The fake-tree test (transcript on #1675) has decoys that must survive and do:
     - `tail -f <root>/server/server.log`;
     - a process mentioning `scripts/watchdog_loop.sh`;
     - a worker of another run's server root.

     Killed: a stand-in driver's child in the driver's session, an orphaned server matched by parsed
     argv, and an exact-argv observer.
     - Refused, with nothing signalled: the pid file naming another checkout's live driver (its own
       `--config` and cwd). Its child survives.
     - Signalled: a dead driver's session holding this run's worker and a `raylet`.
     - Listed but not signalled: a dead session holding only a `raylet`.
     - **Recovery:** a stand-in `bash scripts/recover_stall.sh` mid-sleep in the deploy checkout is
       stopped before the driver, and the stop marker is written. A decoy with
       `bash scripts/recover_stall.sh` only in its command text survives, and the next block's broad
       check still refuses on it.
     - A driver that appears 8 s after the stop, launched by something no rule matched, makes the
       watch fail.
     ```bash
     bash <<'EOF'
     set -euo pipefail
     DEPLOY=/home/josh/projects/chess-worktrees/deploy-main
     LIVE_CHECKOUT=/home/josh/projects/chess
     ROOTS="/home/josh/projects/chess/runs/pbt2_small/server /home/josh/chess-artifacts/runs/pbt2_small_resume/server"
     PORT=45453
     EXPECT=live   # which driver this stop is for: live (the old deployment, before the deploy) or deploy (after it)
     PINNED=/home/josh/projects/chess-worktrees/deploy-main/configs/pbt2_small_live_pinned.yaml
     LIVE_YAML=/home/josh/projects/chess/configs/pbt2_small.yaml   # the old deployment's train.sh default, relative to its cwd
     PIDFILE=/tmp/chess_training.pid   # SHARED by every checkout's train.sh
     STOP_MARKER=/tmp/chess_training.intentional_stop   # train.sh:29; recover_stall.sh refuses while it exists
     WATCH_S=30   # after STOPPED: no new driver, helper or observer may appear for this long
     SELF=" $$ "; q=$$   # this shell and its ancestors are never signalled
     while [ "$q" -gt 1 ]; do q=$(sed 's/.*) //' "/proc/$q/stat" | cut -d' ' -f2); SELF="$SELF$q "; done
     sid() { sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f4; }
     argv() { tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline" | cut -c1-150; }
     has_module() {  # $1 pid, $2 module: the parsed argv holds the element "-m" followed by exactly $2
       local A=() i
       mapfile -d '' -t A 2>/dev/null < "/proc/$1/cmdline" || return 1
       for ((i = 0; i + 1 < ${#A[@]}; i++)); do [ "${A[i]}" = -m ] && [ "${A[i+1]}" = "$2" ] && return 0; done
       return 1
     }
     names_root() {  # $1 pid: an argv VALUE (not a substring of the line) is a server root or a file under one
       local A=() i r
       mapfile -d '' -t A 2>/dev/null < "/proc/$1/cmdline" || return 1
       for ((i = 0; i + 1 < ${#A[@]}; i++)); do
         case "${A[i]}" in --server-root|--password-file|--shared-cache-dir)
           for r in $ROOTS; do case "${A[i+1]}" in "$r"|"$r"/*) return 0 ;; esac; done ;;
         esac
       done
       return 1
     }
     config_of() {  # $1 pid: its parsed --config value, resolved against its own cwd
       local A=() i c=""
       mapfile -d '' -t A 2>/dev/null < "/proc/$1/cmdline" || return 1
       for ((i = 0; i + 1 < ${#A[@]}; i++)); do [ "${A[i]}" = --config ] && c=${A[i+1]}; done
       case "$c" in "") return 1 ;; /*) ;; *) c="$(readlink "/proc/$1/cwd")/$c" ;; esac
       realpath -m "$c"
     }
     identity_of() {  # $1 pid: "deploy", "live" or "other"
       if has_module "$1" chess_anti_engine.run; then
         case "$(readlink "/proc/$1/cwd") $(config_of "$1")" in
           "$DEPLOY $PINNED") echo deploy; return ;;
           "$LIVE_CHECKOUT $LIVE_YAML") echo live; return ;;
         esac
       fi
       echo other
     }
     case "$EXPECT" in deploy|live) ;; *) echo "REFUSE: EXPECT must be deploy or live" >&2; exit 2 ;; esac
     for d in /proc/[0-9]*; do   # any driver of either identity that the pid file does not name: refuse before any signal
       p=${d#/proc/}
       case "$SELF" in *" $p "*) continue ;; esac
       [ "$p" != "$(cat "$PIDFILE" 2>/dev/null)" ] || continue
       i=$(identity_of "$p")
       [ "$i" = other ] || { echo "REFUSE: a $i driver PID $p is alive and $PIDFILE does not name it: $(argv "$p")" >&2; exit 2; }
     done
     session_is_ours() {  # $1 sid of a DEAD driver: only if a member is a server/broker/worker naming this run's root
       local d p m
       for d in /proc/[0-9]*; do
         p=${d#/proc/}
         [ "$(sid "$p")" = "$1" ] || continue
         for m in chess_anti_engine.server.run_server chess_anti_engine.inference chess_anti_engine.worker; do
           if has_module "$p" "$m" && names_root "$p"; then return 0; fi
         done
       done
       return 1
     }
     D=""   # the driver session to signal: set below only after the identity checks
     if [ -s "$PIDFILE" ]; then
       P0=$(cat "$PIDFILE")
       if kill -0 "$P0" 2>/dev/null; then
         [ "$(identity_of "$P0")" = "$EXPECT" ] || { echo "REFUSE: PID $P0 in $PIDFILE is alive but is not the $EXPECT driver ($(identity_of "$P0")): cwd=$(readlink "/proc/$P0/cwd") config=$(config_of "$P0" || echo none) argv=$(argv "$P0")" >&2; exit 2; }
         D=$P0
       elif session_is_ours "$P0"; then
         D=$P0   # driver gone; its session still holds this run's server/broker/workers
       fi
     fi
     is_helper() {  # $1 pid: a recovery helper or an in-flight start of THIS deployment, by exact argv + cwd.
       # The only observer path that can launch training is watchdog_loop.sh:240 `bash scripts/recover_stall.sh`,
       # which ends in `./scripts/train.sh start` (recover_stall.sh:217; argv `/bin/bash ./scripts/train.sh start`).
       local A=()
       mapfile -d '' -t A 2>/dev/null < "/proc/$1/cmdline" || return 1
       [ "${#A[@]}" -ge 2 ] || return 1
       case "${A[0]}" in bash|/bin/bash|/usr/bin/bash) ;; *) return 1 ;; esac
       case "${A[1]} ${A[2]:-}" in
         "scripts/recover_stall.sh "*|"./scripts/train.sh start"|"./scripts/train.sh restart"|"./scripts/train.sh salvage-restart") ;;
         *) return 1 ;;
       esac
       case "$(readlink "/proc/$1/cwd")" in "$DEPLOY"|"$LIVE_CHECKOUT") return 0 ;; esac
       return 1
     }
     is_observer() {  # $1 pid: train.sh's observers, exact argv. The LIVE checkout is included on purpose: the old
       # deployment's own observers must stop too (another checkout's observers never match).
       case "$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline")" in
         "bash scripts/watchdog_loop.sh "|"bash scripts/monitor_fen.sh "|"bash scripts/ratchet_loop.sh ")
           case "$(readlink "/proc/$1/cwd")" in "$DEPLOY"|"$LIVE_CHECKOUT") return 0 ;; esac ;;
       esac
       return 1
     }
     targets() {  # what this block signals; each rule is narrow, nothing is a pattern over the command line
       local d p m
       for d in /proc/[0-9]*; do
         p=${d#/proc/}
         case "$SELF" in *" $p "*) continue ;; esac
         if [ -n "$D" ] && [ "$(sid "$p")" = "$D" ]; then echo "$p"; continue; fi  # the driver's session (train.sh starts it with setsid)
         for m in chess_anti_engine.server.run_server chess_anti_engine.inference chess_anti_engine.worker; do
           if has_module "$p" "$m" && names_root "$p"; then echo "$p"; continue 2; fi  # orphaned server, broker, worker
         done
         if is_observer "$p" || is_helper "$p"; then echo "$p"; fi
       done | sort -u
     }
     watchers() {  # observers and recovery helpers: stopped BEFORE the driver, or a recovery races the stop
       local d p
       for d in /proc/[0-9]*; do
         p=${d#/proc/}
         case "$SELF" in *" $p "*) continue ;; esac
         if is_observer "$p" || is_helper "$p"; then echo "$p"; fi
       done | sort -u
     }
     touch "$STOP_MARKER"   # as train.sh stop does: a recovery that has not yet passed its guard now refuses
     H=$(watchers)
     if [ -n "$H" ]; then
       for p in $H; do echo "TERM watcher $p $(argv "$p")"; done
       kill -TERM $H 2>/dev/null || true
       for _ in $(seq 30); do [ -z "$(watchers)" ] && break; sleep 1; done
       [ -z "$(watchers)" ] || { for p in $(watchers); do echo "  still alive: $p $(argv "$p")" >&2; done; echo "FAIL: observers/recovery helpers did not stop; kill them by PID and rerun" >&2; exit 1; }
     fi
     W=""; for p in $(targets); do if has_module "$p" chess_anti_engine.worker; then W="$W $p"; fi; done
     if [ -n "$W" ]; then   # workers first: their SIGTERM handler suspends in-flight games (train.sh's drain)
       for p in $W; do echo "TERM worker $p $(argv "$p")"; done
       kill -TERM $W 2>/dev/null || true
       for _ in $(seq 90); do A=""; for p in $W; do if kill -0 "$p" 2>/dev/null; then A=1; fi; done; [ -z "$A" ] && break; sleep 1; done
     fi
     P=$(targets)
     if [ -n "$P" ]; then
       for p in $P; do echo "TERM $p $(argv "$p")"; done
       kill -TERM $P 2>/dev/null || true
       for _ in $(seq 60); do [ -z "$(targets)" ] && break; sleep 1; done
     fi
     P=$(targets); U=""
     if [ -z "$D" ] && [ -n "${P0:-}" ]; then   # a dead driver's session that could not be proven ours: listed, never signalled
       for d in /proc/[0-9]*; do if [ "$(sid "${d#/proc/}")" = "$P0" ]; then U="$U ${d#/proc/}"; fi; done
     fi
     if [ -n "$P" ] || [ -n "$U" ] || [ -n "$(ss -Hltn "( sport = :$PORT )")" ]; then
       for p in $P; do echo "  still alive: $p $(argv "$p")" >&2; done
       for p in $U; do echo "  not signalled (session $P0, not provably this run's): $p $(argv "$p")" >&2; done
       [ -z "$(ss -Hltn "( sport = :$PORT )")" ] || echo "  port $PORT is still bound: $(ss -Hltnp "( sport = :$PORT )")" >&2
       echo "FAIL: not stopped; stop the listed PIDs by hand (kill <PID>), then rerun this block" >&2
       exit 1
     fi
     for _ in $(seq $((WATCH_S / 3))); do   # a start already past its guard could still be launching a driver
       sleep 3
       for d in /proc/[0-9]*; do
         p=${d#/proc/}
         case "$SELF" in *" $p "*) continue ;; esac
         if has_module "$p" chess_anti_engine.run || is_observer "$p" || is_helper "$p"; then
           echo "FAIL: $p appeared after the stop: $(argv "$p"); stop it by PID and rerun" >&2; exit 1
         fi
       done
     done
     echo "STOPPED: nothing in the driver's session, no server/broker/worker naming this run's server root, no observer or recovery helper, port $PORT free, no new driver for ${WATCH_S}s"
     EOF
     ```
   - **What a wrong start leaves behind:** a new `experiment_state-*.json` and a checkpoint in
     `<run>/tune` that the next `--resume` would pick up, plus replay and server writes and new per-PID
     harvest files.
   - The blocks move the affected dirs into a quarantine dir
     `/home/josh/chess-artifacts/rollback/aborted_<time>_<pid>`, restore from the freeze and compare
     against the freeze's manifest files. Nothing is deleted.
   - **Decision B (copy):**
     ```bash
     bash <<'EOF'
     set -euo pipefail
     FROZEN=/home/josh/chess-artifacts/rollback/live_727
     COPY=/home/josh/chess-artifacts/runs/pbt2_small_resume
     Q=/home/josh/chess-artifacts/rollback/aborted_$(date +%Y%m%dT%H%M%S)_$$
     refuse() { echo "REFUSE: $*" >&2; exit 2; }
     ROOTS="/home/josh/projects/chess/runs/pbt2_small/server /home/josh/chess-artifacts/runs/pbt2_small_resume/server"
     PORT=45453
     PIDFILE=/tmp/chess_training.pid
     SELF=" $$ "; q=$$   # this shell and its ancestors are never "of this run"
     while [ "$q" -gt 1 ]; do q=$(sed 's/.*) //' "/proc/$q/stat" | cut -d' ' -f2); SELF="$SELF$q "; done
     own_pids() {  # this run's processes: the driver (pid file); server, broker and workers (their argv names a server root); train.sh's observers
       if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then cat "$PIDFILE"; fi
       for d in /proc/[0-9]*; do
         case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
         a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
         hit=0
         for r in $ROOTS; do case "$a" in *"$r"*) hit=1 ;; esac; done
         case "$a" in *scripts/watchdog_loop.sh*|*scripts/monitor_fen.sh*|*scripts/ratchet_loop.sh*|*scripts/recover_stall.sh*|*"scripts/train.sh start"*|*"scripts/train.sh restart"*|*"scripts/train.sh salvage-restart"*) hit=1 ;; esac
         if [ "$hit" = 1 ]; then echo "${d#/proc/}"; fi
       done | sort -u
     }
     ray_pids() {  # Ray (host-wide: train.sh's own stop treats Ray the same way)
       for d in /proc/[0-9]*; do
         case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
         a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
         case "$a" in "ray::"*|*/raylet*|*" raylet "*) echo "${d#/proc/}" ;; esac
       done | sort -u
     }
     require_stopped() {
       P="$(own_pids) $(ray_pids)"
       if [ -n "$(echo $P)" ] || [ -n "$(ss -Hltn "( sport = :$PORT )")" ]; then
         for p in $P; do echo "  alive: $p $(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | cut -c1-150)" >&2; done
         [ -z "$(ss -Hltn "( sport = :$PORT )")" ] || echo "  port $PORT is still bound" >&2
         refuse "processes of this run are alive; run the stop block first"
       fi
     }
     listing() {
       [ -d "$1" ] && [ -n "$(ls -A "$1")" ] || refuse "missing or empty dir: $1"
       (cd "$1" && find . \( -type d -printf '%P d\n' \) -o -printf '%P %y %s %T@ %l\n' | LC_ALL=C sort)
     }
     require_stopped
     [ -s "$FROZEN/MANIFEST.sha256" ] || refuse "no freeze at $FROZEN"
     sha256sum -c --quiet "$FROZEN/MANIFEST.sha256" || refuse "the freeze manifests changed"
     for d in tune replay server; do
       listing "$FROZEN/$d" | cmp -s - "$FROZEN/MANIFEST.$d" || refuse "the frozen $d no longer matches its manifest"
     done
     (cd "$FROZEN/tune" && sha256sum -c --quiet "$FROZEN/MANIFEST.ckpt727") || refuse "the frozen checkpoint_000727 bytes changed"
     [ -d "$COPY" ] || refuse "no copy at $COPY"
     [ ! -e "$Q" ] || refuse "$Q exists"
     mkdir -p "$Q"
     mv "$COPY" "$Q/"
     mkdir -p "$COPY"
     rsync -a "$FROZEN/tune" "$FROZEN/replay" "$FROZEN/server" "$COPY/"
     for d in tune replay server; do
       listing "$COPY/$d" | cmp -s - "$FROZEN/MANIFEST.$d" || { echo "FAIL: $COPY/$d differs" >&2; exit 1; }
     done
     (cd "$COPY/tune" && sha256sum -c --quiet "$FROZEN/MANIFEST.ckpt727") || { echo "FAIL: restored checkpoint_000727 bytes differ" >&2; exit 1; }
     echo "ABORT OK: $COPY is the freeze again; the aborted copy is kept in $Q"
     EOF
     ```
   - **In place: OWNER-APPROVED DESTRUCTIVE STEP.** It replaces the live run dirs and moves new or changed
     harvest files aside (`mv` within `/home`, so a rename). Ask before running it.
     ```bash
     bash <<'EOF'
     set -euo pipefail
     LIVE_RUN=/home/josh/projects/chess/runs/pbt2_small
     HDIR=/home/josh/projects/chess/data/harvest
     FROZEN=/home/josh/chess-artifacts/rollback/live_727
     Q=/home/josh/chess-artifacts/rollback/aborted_$(date +%Y%m%dT%H%M%S)_$$
     refuse() { echo "REFUSE: $*" >&2; exit 2; }
     ROOTS="/home/josh/projects/chess/runs/pbt2_small/server /home/josh/chess-artifacts/runs/pbt2_small_resume/server"
     PORT=45453
     PIDFILE=/tmp/chess_training.pid
     SELF=" $$ "; q=$$   # this shell and its ancestors are never "of this run"
     while [ "$q" -gt 1 ]; do q=$(sed 's/.*) //' "/proc/$q/stat" | cut -d' ' -f2); SELF="$SELF$q "; done
     own_pids() {  # this run's processes: the driver (pid file); server, broker and workers (their argv names a server root); train.sh's observers
       if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then cat "$PIDFILE"; fi
       for d in /proc/[0-9]*; do
         case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
         a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
         hit=0
         for r in $ROOTS; do case "$a" in *"$r"*) hit=1 ;; esac; done
         case "$a" in *scripts/watchdog_loop.sh*|*scripts/monitor_fen.sh*|*scripts/ratchet_loop.sh*|*scripts/recover_stall.sh*|*"scripts/train.sh start"*|*"scripts/train.sh restart"*|*"scripts/train.sh salvage-restart"*) hit=1 ;; esac
         if [ "$hit" = 1 ]; then echo "${d#/proc/}"; fi
       done | sort -u
     }
     ray_pids() {  # Ray (host-wide: train.sh's own stop treats Ray the same way)
       for d in /proc/[0-9]*; do
         case "$SELF" in *" ${d#/proc/} "*) continue ;; esac
         a=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
         case "$a" in "ray::"*|*/raylet*|*" raylet "*) echo "${d#/proc/}" ;; esac
       done | sort -u
     }
     require_stopped() {
       P="$(own_pids) $(ray_pids)"
       if [ -n "$(echo $P)" ] || [ -n "$(ss -Hltn "( sport = :$PORT )")" ]; then
         for p in $P; do echo "  alive: $p $(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | cut -c1-150)" >&2; done
         [ -z "$(ss -Hltn "( sport = :$PORT )")" ] || echo "  port $PORT is still bound" >&2
         refuse "processes of this run are alive; run the stop block first"
       fi
     }
     listing() {
       [ -d "$1" ] && [ -n "$(ls -A "$1")" ] || refuse "missing or empty dir: $1"
       (cd "$1" && find . \( -type d -printf '%P d\n' \) -o -printf '%P %y %s %T@ %l\n' | LC_ALL=C sort)
     }
     hlisting() {  # per-PID harvest files (name size mtime); an empty listing is allowed
       [ -d "$HDIR" ] || refuse "missing dir: $HDIR"
       find "$HDIR" -maxdepth 1 -type f -name 'blindspot_live*' -printf '%f %s %T@\n' | LC_ALL=C sort
     }
     require_stopped
     [ -s "$FROZEN/MANIFEST.sha256" ] || refuse "no freeze at $FROZEN"
     sha256sum -c --quiet "$FROZEN/MANIFEST.sha256" || refuse "the freeze manifests changed"
     for d in tune replay server; do
       listing "$FROZEN/$d" | cmp -s - "$FROZEN/MANIFEST.$d" || refuse "the frozen $d no longer matches its manifest"
       [ -d "$LIVE_RUN/$d" ] || refuse "no $LIVE_RUN/$d to move aside"
     done
     (cd "$FROZEN/tune" && sha256sum -c --quiet "$FROZEN/MANIFEST.ckpt727") || refuse "the frozen checkpoint_000727 bytes changed"
     hlisting > /dev/null
     [ ! -e "$Q" ] || refuse "$Q exists"
     mkdir -p "$Q/harvest"
     mv "$LIVE_RUN/tune" "$LIVE_RUN/replay" "$LIVE_RUN/server" "$Q/"
     hlisting | LC_ALL=C comm -23 - "$FROZEN/MANIFEST.harvest" | while read -r name _size _mtime; do
       mv "$HDIR/$name" "$Q/harvest/"   # new, or changed since the freeze
     done
     rsync -a "$FROZEN/tune" "$FROZEN/replay" "$FROZEN/server" "$LIVE_RUN/"
     for d in tune replay server; do
       listing "$LIVE_RUN/$d" | cmp -s - "$FROZEN/MANIFEST.$d" || { echo "FAIL: $LIVE_RUN/$d differs" >&2; exit 1; }
     done
     (cd "$LIVE_RUN/tune" && sha256sum -c --quiet "$FROZEN/MANIFEST.ckpt727") || { echo "FAIL: restored checkpoint_000727 bytes differ" >&2; exit 1; }
     hlisting | cmp -s - "$FROZEN/MANIFEST.harvest" || {
       echo "FAIL: $HDIR differs from the frozen listing: a frozen file was appended to (its moved copy is in $Q/harvest)" >&2; exit 1; }
     echo "ABORT OK: $LIVE_RUN/{tune,replay,server} and the $HDIR listing are the freeze again; the aborted state is kept in $Q"
     EOF
     ```
   - **Proof that the abort worked:** the block ends with `ABORT OK`. It prints that only after every dir
     listing has compared equal to its freeze manifest file (`cmp`), the restored `checkpoint_000727` has
     passed `sha256sum -c`, and (in place) the harvest listing equals the frozen one. So no wrong-start
     `experiment_state-*.json`, checkpoint or harvest file is left.
   - **Testing.** These blocks were run on a fake tree, with only their path lines rewritten:
     - in a fresh `env -i bash` and in a shell holding stale `L`/`F`/`COPY`/`manifest` definitions;
     - first run and rerun;
     - with a wrong start present and absent;
     - with a damaged or missing freeze, a same-size same-mtime change to the frozen `trainer.pt`, a
       symlinked `holdout.npz`, a frozen harvest file appended by a reused PID, and live training;
     - and, for the launch gate, a `train.sh` that refuses, a driver that dies, a `salvage` start and a
       `checkpoint` start.

     The transcript is on #1675.
   - **Run read-only against the real live tree (2026-12-03):**
     - the freeze block, up to its first write: it refuses only at `trainer.pt must be a regular file`,
       which is expected until decision A's copy is done;
     - the in-place abort's and the launch's live preconditions, as listings only (see the #1675 reply).
   - Fix the cause before relaunching.

   Before #1685 (merged at `8e0808309`), a missed resume wrote a new trial seeded from `bt4heads_iter100`
   with its PID state, and nothing refused it. Now a `--resume` that finds nothing to resume raises
   instead.

**Owner decisions (yes/no):**
- A. Restore `trainer.pt` and `holdout.npz` from `<archive>` and resume the iteration-1719 net?
- B. Resume from a copy under `chess-artifacts/` (recommended; blocker 2's fix is merged at `8e0808309` and must be in the deploy checkout) rather than in place?
- C. Accept main's search and label fixes as window 1's Confounds, with no prior GPU identity measurement?
- D. Keep `theoretical_wdl` for window 1 and switch to `rule50_v1` in window 2 (recommended), rather than
  switching at the deploy?
- E. Stop the RL proof's GPU work for the restart slot?
- F. (Optional, arenas only) write `GPU_IDLE_BASELINE`?
- G. Keep the ratchet, the FEN monitor and auto-feed disabled on the deploy checkout? This is the default:
  the sentinel block copies the live markers, and re-enabling any of them is this decision.
- H. Merge #1690 before the deploy? Recommended, not a blocker: the checklist's own blocks do not need it.
  Without it, the deploy checkout's unattended `recover_stall.sh` kills drivers and Ray daemons host-wide
  (`pkill -9 -f`) and ignores a stop issued during its GPU wait. `train.sh stop` also stops host-wide Ray
  and whatever driver the shared pid file names.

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
