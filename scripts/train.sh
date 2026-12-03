#!/bin/bash
# Usage: ./scripts/train.sh [start|stop|status|log|restart|salvage-export|salvage-restart|best-save|best-list]
#
# salvage-export [--top-n N] [--out DIR] [--metric KEY] [--no-copy-replay] [--dry-run]
#   Export top-N trial seeds (checkpoint + replay) from the current tune run
#   into a salvage pool. Does not touch the running process. If --out is
#   omitted the pool lands under $WORK_DIR/salvage/<run-id>_<timestamp>/.
#   --dry-run prints selected trials/checkpoints without copying files.
#
# salvage-restart POOL_DIR [--no-pid] [--no-optimizer] [--reinit-volatility] [--donor-config]
#   Stop training, then start it again pointing at POOL_DIR. Defaults restore
#   the donor PID state and full trainer state but NOT the donor's LR/config.
#   Pass --no-pid / --no-optimizer to flip those defaults.
#
# best-save LABEL [--iter N]
#   Snapshot the active trial's best_regret dir (lowest regret unless --iter N
#   names a specific iteration) plus the current replay_shards into
#   data/best_pools/LABEL/ as a valid salvage pool — restore-compatible with
#   salvage-restart. Ray rotates trial dirs; this is the one persistent copy.
#
# best-list
#   Enumerate pools under data/best_pools/ with regret/iter/size metadata.
#
set -e

CONFIG="${TRAIN_CONFIG:-configs/pbt2_small.yaml}"
LOG="/tmp/chess_training.log"
PIDFILE="/tmp/chess_training.pid"
STOP_MARKER="/tmp/chess_training.intentional_stop"
LAUNCH_RECORD="${TRAIN_LAUNCH_RECORD:-scratchpad/train_launch.env}"
WORK_DIR="${TRAIN_WORK_DIR:-runs/pbt2_small}"
BEST_POOLS_DIR="${TRAIN_BEST_POOLS_DIR:-data/best_pools}"
# Rolling top-N auto-save written by _update_best_regret_checkpoints. Matches
# TrialConfig.best_regret_checkpoints_dir default in trial_config.py.
AUTO_BEST_REGRET_DIR="${TRAIN_AUTO_BEST_REGRET_DIR:-data/best_regret_checkpoints}"

cd "$(dirname "$0")/.."
# shellcheck source=scripts/run_session_lib.sh
. scripts/run_session_lib.sh
# The run tag goes on the driver alone (see start()); inherited from a caller it
# would tag this script's observers too, and recovery would kill them as the run.
unset CAE_RUN_CHECKOUT

# ⚑ LOAD-BEARING (audit R3). torch's `cuda.is_available()` takes one of two
# paths: with this set it asks NVML, without it it calls `cudaGetDeviceCount`,
# which initializes the CUDA driver via `cuInit` -- the call that never returns
# on a wedged WSL2 dxg bridge. So without this, merely *probing whether a GPU
# exists* is a hang point, before any watchdog stage is open.
#
# It was set in the live run only because it was inherited from the operator's
# interactive shell; it appeared in no tracked file, so a run started from
# systemd/cron would have lost it silently. Exported here so every child --
# ray, the trainable, the broker and every worker -- gets it. The worker and
# broker entry points also `setdefault` it in code (`pin_nvml_cuda_check`) for
# the case where they are launched directly rather than through this script.
export PYTORCH_NVML_BASED_CUDA_CHECK="${PYTORCH_NVML_BASED_CUDA_CHECK:-1}"

# ⚑ THE LIVE CONFIG, BY ABSOLUTE PATH, for the offline instruments.
# `scripts/audit_targets.py`, `scripts/arena_standard.py --search-shape
# training`, `scripts/value_regret.py` and `scripts/probe_policy_targets.py`
# all have to know which file the running trial re-reads, and it is NOT the
# in-tree `configs/pbt2_small.yaml` of whatever worktree they were started
# from: CLAUDE.md mandates a worktree for branch work, and the live tree is the
# only writer of the live yaml with edits routinely uncommitted.
#
# Exported HERE because a guard that has to be armed by hand is disarmed by
# default, and the default is the case that produced the #227 finding: run from
# a worktree with this unset, `audit_targets.py` scored the wrong shape and
# printed a line saying the config matched "live". It now REFUSES instead.
#
# ⚑ ITS REACH IS TRAINING AND ITS DESCENDANTS, AND NOTHING ELSE. The documented
# invocation is `./scripts/train.sh start`, i.e. this script runs in a
# SUBPROCESS and cannot modify the shell that launched it. So an operator who
# starts training and then runs `audit_targets.py` from that SAME terminal
# still has the variable unset and hits the refusal — which is fail-closed and
# therefore safe, but it means this export does NOT make the authoritative case
# the ordinary one for offline instruments. Only a `source`d line in the
# operator's shell profile does; docs/operations.md says so.
#
# `${VAR:-}` so an operator pointing it at another file (a historical config,
# a second trial) still wins. Set after the `cd` above, so `$PWD` is the repo
# root and the exported path is absolute — an instrument run from any CWD
# resolves the same file. `$TRAIN_CONFIG` may itself be absolute, hence the
# case rather than an unconditional `$PWD/`.
case "$CONFIG" in
    /*) _live_config_path="$CONFIG" ;;
    *)  _live_config_path="$PWD/$CONFIG" ;;
esac
_LIVE_CONFIG_DERIVED=0
[ -n "${CHESS_ANTI_ENGINE_LIVE_CONFIG:-}" ] || _LIVE_CONFIG_DERIVED=1
export CHESS_ANTI_ENGINE_LIVE_CONFIG="${CHESS_ANTI_ENGINE_LIVE_CONFIG:-$_live_config_path}"
unset _live_config_path

clear_pause_markers() {
    if [ "${TRAIN_KEEP_PAUSE_MARKERS:-0}" = "1" ]; then
        return 0
    fi
    local tune_dir="$WORK_DIR/tune"
    [ -d "$tune_dir" ] || return 0

    local ts
    ts="$(date +%Y%m%d_%H%M%S)"
    local cleared=0
    local marker
    for marker in "$tune_dir/pause.txt" "$tune_dir"/train_trial_*/pause.txt; do
        [ -f "$marker" ] || continue
        mv "$marker" "$marker.cleared_$ts"
        cleared=$((cleared + 1))
    done
    if [ "$cleared" -gt 0 ]; then
        echo "Cleared $cleared stale pause marker(s) under $tune_dir."
    fi
}

check_c_extensions() {
    if [ "${TRAIN_SKIP_C_EXT_CHECK:-0}" = "1" ]; then
        return 0
    fi
    if ! PYTHONPATH=. python3 scripts/check_c_extensions_fresh.py --quiet \
        --min-gcc-major 15 --require-production-recipe --check-symbols; then
        echo "Refusing to start training on these C extensions." >&2
        echo "  Bypass (runs whatever is built): TRAIN_SKIP_C_EXT_CHECK=1 $0 ..." >&2
        return 1
    fi
}

# restart = gate, stop, start. ⚑ The extension gate runs BEFORE stop: start()
# runs it too, but by then the live job is already down, so a rejection there
# would turn a restart into an outage. start() keeps its own call for plain
# `start` and as a re-check.
restart_training() {
    check_c_extensions || return 1
    stop
    start "$@"
}

# WORK_DIR := the directory run.py will use, resolved ONCE the way run.py
# resolves it: a forwarded `--work-dir` wins, else the `work_dir` of the yaml
# run.py loads ($CONFIG, which start() has already set to a forwarded
# `--config`; argparse defaults come from that yaml,
# `ap.set_defaults(**cfg_defaults)`), else run.py's default `runs`; relative
# to the repo root (the cwd here).
# $TRAIN_WORK_DIR, when set, must name the same directory or start refuses.
# Every later use (state probe, resume decision, observers) reads this value.
resolve_work_dir() {
    local cli_wd="$1" wd
    if ! wd=$(PYTHONPATH=. python3 - "$CONFIG" "$cli_wd" <<'PY'
import os
import sys

from chess_anti_engine.utils import flatten_run_config_defaults, load_yaml_file

cfg = flatten_run_config_defaults(load_yaml_file(sys.argv[1]) or {})
print(os.path.realpath(sys.argv[2] or str(cfg.get("work_dir") or "runs")))
PY
    ); then
        echo "Refusing to start: cannot read work_dir from $CONFIG." >&2
        return 1
    fi
    if [ -n "${TRAIN_WORK_DIR:-}" ] && [ "$(realpath -m "$TRAIN_WORK_DIR")" != "$wd" ]; then
        echo "Refusing to start: TRAIN_WORK_DIR=$TRAIN_WORK_DIR but run.py would use $wd" >&2
        echo "  (${cli_wd:+--work-dir $cli_wd}${cli_wd:-work_dir in $CONFIG}); make the two name the same directory." >&2
        return 1
    fi
    WORK_DIR="$wd"
    export TRAIN_WORK_DIR="$WORK_DIR"   # observers (train_watchdog.py:72) follow the same directory
}

start() {
    if running; then
        echo "Already running (PID $(cat "$PIDFILE"))"
        return 1
    fi
    # Strip our own --fresh flag (not passed to run.py) and detect --resume /
    # --salvage-seed-pool-dir so auto-resume only kicks in when the caller
    # didn't specify intent. This prevents silently starting a fresh trial and
    # dropping a live one when restarting after a stop.
    local extra_args=() has_resume=0 has_salvage=0 fresh=0 cli_wd="" next_wd=0 next_cfg=0
    for a in "$@"; do
        if [ "$next_wd" = 1 ]; then cli_wd="$a"; next_wd=0; extra_args+=("$a"); continue; fi
        # A forwarded --config is the yaml run.py loads (its pre-parse keeps the
        # LAST --config, and ours comes first): it becomes $CONFIG, passed once.
        if [ "$next_cfg" = 1 ]; then CONFIG="$a"; next_cfg=0; continue; fi
        case "$a" in
            --work-dir)              next_wd=1; extra_args+=("$a") ;;
            --work-dir=*)            cli_wd="${a#--work-dir=}"; extra_args+=("$a") ;;
            --w|--wo|--wor|--work|--work-|--work-d|--work-di|--w=*|--wo=*|--wor=*|--work=*|--work-=*|--work-d=*|--work-di=*)
                # run.py's argparse would take this abbreviation as --work-dir;
                # this parser would not, and would probe the wrong directory.
                echo "Refusing: spell the work dir option out as --work-dir (got '$a')." >&2
                return 1 ;;
            --config)                next_cfg=1 ;;
            --config=*)              CONFIG="${a#--config=}" ;;
            --c|--co|--con|--conf|--confi|--c=*|--co=*|--con=*|--conf=*|--confi=*)
                # Same for --config (`--c` is ambiguous to run.py and fails in
                # the background; the rest it takes as --config).
                echo "Refusing: spell the config option out as --config (got '$a')." >&2
                return 1 ;;
            --fresh)                 fresh=1 ;;
            --resume)                has_resume=1; extra_args+=("$a") ;;
            --salvage-seed-pool-dir) has_salvage=1; extra_args+=("$a") ;;
            *)                       extra_args+=("$a") ;;
        esac
    done
    if [ "$next_cfg" = 1 ] || [ "$next_wd" = 1 ]; then
        echo "Refusing: --config / --work-dir needs a value." >&2
        return 1
    fi
    # Offline instruments follow the yaml the run actually loads, unless the
    # operator pointed them elsewhere.
    if [ "$_LIVE_CONFIG_DERIVED" = 1 ]; then
        case "$CONFIG" in
            /*) export CHESS_ANTI_ENGINE_LIVE_CONFIG="$CONFIG" ;;
            *)  export CHESS_ANTI_ENGINE_LIVE_CONFIG="$PWD/$CONFIG" ;;
        esac
    fi
    # run.py takes its work_dir from --work-dir or the yaml, never from
    # $TRAIN_WORK_DIR: resolve it once, so the auto-resume test below looks
    # where the run will start (else: a fresh start over, and pruning of,
    # whatever run.py names, or a --resume of a dir with nothing in it).
    resolve_work_dir "$cli_wd" || return 1
    if [ "$fresh" = "0" ] && [ "$has_resume" = "0" ] && [ "$has_salvage" = "0" ]; then
        if ls "$WORK_DIR"/tune/experiment_state-*.json >/dev/null 2>&1; then
            echo "Detected prior tune state under $WORK_DIR/tune — auto-resuming."
            echo "  To start fresh instead, pass --fresh (needs tune_keep_last_experiments >= 2;"
            echo "  with 1, a fresh start over existing artifacts is refused) or use a new"
            echo "  work_dir. --resume of a trial with a Ray checkpoint ignores"
            echo "  --salvage-seed-pool-dir."
            extra_args+=("--resume")
        fi
    fi
    # Synchronous, because the launch below is backgrounded and this script
    # would otherwise exit 0 on run.py's own NothingToResumeError.
    if [ "$has_resume" = "1" ] && ! ls "$WORK_DIR"/tune/experiment_state-*.json >/dev/null 2>&1; then
        echo "Refusing: --resume, but there is nothing to resume under $WORK_DIR/tune." >&2
        return 1
    fi
    # An explicit fresh start (--fresh, or a salvage seed pool) is the opt-in
    # to prune an existing run's tune dir; run.py refuses it otherwise.
    if [ "$has_resume" = "0" ] && { [ "$fresh" = "1" ] || [ "$has_salvage" = "1" ]; }; then
        extra_args+=("--fresh-over-existing")
    fi
    check_c_extensions
    clear_pause_markers
    # Re-arm the watchdog flat-clock: a stale state file (rows + wall_time from a
    # prior stall) makes the first post-start poll read >90min-flat and false-fire
    # auto-recovery on the freshly-started trainer. Clearing it forces a fresh
    # first-observation baseline. The recovery cooldown stamp is NOT cleared:
    # recover_stall.sh calls this start path, so clearing it here would erase the
    # anti-flap cooldown after every auto-recovery and the "re-stall within
    # cooldown -> NEEDS HUMAN" escalation could never trigger.
    rm -f /tmp/chess_watchdog_state.json
    # Re-arm the transition-only alerter too. The loop clears these itself on its
    # first OK poll, so this only matters in the case that actually bites: a start
    # that FAILS before any OK poll happens. There the stored key still says
    # CRASHED, the immediate re-crash reads as "same state as last time I
    # alerted", and the alert is swallowed. A de-duplicating alerter that is not
    # reset on start goes silent exactly once — on the first failure after a
    # restart, i.e. the one worth hearing about.
    # These paths are the defaults in scripts/watchdog_loop.sh
    # (WATCHDOG_LAST_ALERT_F / WATCHDOG_LAST_ESCALATE_F); the env overrides there
    # are test seams and are never set in production.
    rm -f /tmp/chess_watchdog_last_alert /tmp/chess_watchdog_last_escalate
    echo "Starting training with $CONFIG ${extra_args[*]:+(extra: ${extra_args[*]})}..."
    # Inductor compile parallelism — without these, autotune is single-threaded
    # and uses ~6% of available CPU. COMPILE_THREADS parallelizes codegen
    # across candidate kernels; AUTOTUNE_IN_SUBPROC isolates each candidate's
    # benchmark in a subprocess so a config that overflows shared memory
    # (RTX 5090 hits this with max-autotune block sizes) crashes its own
    # process instead of polluting the parent's CUDA context, and lets
    # candidates benchmark concurrently. FX_GRAPH_CACHE persists traced
    # graphs across runs alongside the kernel cache.
    # CAE_RUN_CHECKOUT tags the driver and, by inheritance, every process it
    # spawns: recover_stall.sh identifies a dead driver's orphans by it.
    CAE_RUN_CHECKOUT="$(pwd -P)" \
    PYTHONPATH=. \
    TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-16}" \
    TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC="${TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC:-1}" \
    TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}" \
    setsid nohup python3 -m chess_anti_engine.run \
        --config "$CONFIG" --mode tune "${extra_args[@]}" \
        < /dev/null \
        > "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    echo "Started PID $! — log: $LOG"
    # What this run was launched with, for recover_stall.sh's restart (a bare
    # `start` would resolve the default yaml and refuse on TRAIN_WORK_DIR).
    # This checkout's file, not beside the pid file, which every checkout shares.
    mkdir -p "$(dirname "$LAUNCH_RECORD")"
    printf 'config=%s\nwork_dir_arg=%s\n' "$CONFIG" "$cli_wd" > "$LAUNCH_RECORD"
    export TRAIN_CONFIG="$CONFIG"   # and the observers (watchdog -> recovery) inherit it
    rm -f "$STOP_MARKER"
    start_observers
}

# Observers resume WITH training so nothing is forgotten (2026-07-13, user):
# watchdog_loop (stall detection + AUTO-RECOVERY via recover_stall.sh on a
# confirmed stall; disable with WATCHDOG_AUTO_RECOVER=0; alerts and recovery
# suppressed while $STOP_MARKER exists) and monitor_fen (panels + value trend
# + seed retire/probation; internally idles while the trainer is down so seed
# logic never burns compute against a stopped run).
start_observers() {
    if ! pgrep -f "scripts/watchdog_loop.sh" >/dev/null; then
        setsid nohup bash scripts/watchdog_loop.sh < /dev/null \
            > /dev/null 2>&1 &
        echo "Started watchdog_loop (PID $!) — log: scratchpad/watchdog.log"
    fi
    if ! pgrep -f "scripts/monitor_fen.sh" >/dev/null; then
        setsid nohup bash scripts/monitor_fen.sh < /dev/null \
            > scratchpad/live_read/monitor_fen.out 2>&1 &
        echo "Started monitor_fen (PID $!) — log: scratchpad/live_read/monitor/monitor.log"
    fi
    # ⚑ The ratchet is OPT-OUT via a sentinel, because killing the process is NOT
    # durable — this block re-spawns it on every `start`, so a `kill` survives only
    # until the next restart. Disabled 2026-08-10: a CONTENDED arena costs 2.77x
    # slower iterations (833s vs 300s) and returned 70/84 games where a PARKED one
    # returns ~400, i.e. twice the training for a third of the data. Run it by hand
    # instead: `bash scripts/daily_gate_ratchet.sh`. Re-enable by deleting the file.
    if [ -f .ratchet_disabled ]; then
        echo "ratchet_loop DISABLED by .ratchet_disabled — run it manually when wanted"
    elif ! pgrep -f "scripts/ratchet_loop.sh" >/dev/null; then
        setsid nohup bash scripts/ratchet_loop.sh < /dev/null \
            > /dev/null 2>&1 &
        echo "Started ratchet_loop (PID $!) — log: scratchpad/ratchet_loop.log"
    fi
}

# Stop THIS run's Ray and whatever else of the run outlived the driver: every
# process in the driver's session (`$1`, the driver PID) except the selfplay
# workers. Replaces a bare `ray stop` plus `pkill -9 -f 'ray::'` and
# `pkill -9 -f raylet`, which hit every Ray job on the host (#1675 review).
# Selfplay workers are left to the orphan pass below, which gives them their
# SIGTERM grace; the old pkill patterns never matched them either.
stop_run_ray() {
    local sid="$1" p a ray="" left w
    for p in $(cae_session_pids "$sid"); do
        a=$(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline") || continue
        case "$a" in *"-m chess_anti_engine.worker "*|*"-m chess_anti_engine.worker") continue ;; esac
        ray="$ray $p"
    done
    [ -n "$ray" ] || return 0
    # shellcheck disable=SC2086
    kill -TERM $ray 2>/dev/null || true
    for w in 1 2 3 4 5; do
        left=""
        for p in $ray; do if kill -0 "$p" 2>/dev/null; then left="$left $p"; fi; done
        [ -n "$left" ] || return 0
        sleep 1
    done
    echo "Force killing this run's remaining session processes:$left"
    # shellcheck disable=SC2086
    kill -9 $left 2>/dev/null || true
}

stop() {
    if ! running; then
        echo "Not running"
        return 0
    fi
    local pid=$(cat "$PIDFILE")
    if ! cae_is_checkout_driver "$pid" "$(pwd -P)"; then
        echo "Refusing to stop PID $pid from $PIDFILE: not a chess_anti_engine.run driver started from $(pwd -P)." >&2
        echo "  cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null) argv=$(tr '\0' ' ' 2>/dev/null < "/proc/$pid/cmdline" | cut -c1-200)" >&2
        echo "  $PIDFILE is shared by every checkout; stop that run from its own checkout." >&2
        return 1
    fi
    # `start` makes the driver a session leader (setsid), which is what lets
    # stop_run_ray find its Ray processes by session. A driver started any other
    # way has sid != pid: say so, and report Ray as not stopped at the end.
    local dsid
    dsid=$(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null | cut -d' ' -f4)
    if [ "$dsid" != "$pid" ]; then
        echo "WARNING: driver $pid is not a session leader (sid=$dsid): it was not started by train.sh start," >&2
        echo "  so its Ray processes cannot be found by session and will NOT be stopped here." >&2
    fi
    # Mark the stop as intentional BEFORE killing so the watchdog never alerts
    # on a stop the operator asked for (it keeps watching; a later crash or a
    # forgotten restart still shows in its log, just not as an alert).
    touch "$STOP_MARKER"

    # ── Drain selfplay BEFORE anything is killed ─────────────────────────────
    # Workers are subprocess grandchildren of `ray::ImplicitFunc.train`, NOT of
    # $pid, so `kill "$pid"` below never reaches them (verified 2026-07-31:
    # ps -o ppid on all four live workers gives the trial actor, not the driver).
    # Every in-flight game was therefore discarded on an operator pause:
    # `resumed games=0` on all four workers, versus `resumed games=24
    # records=731` across a graceful session restart. Those discarded games are
    # what makes the next window length-truncated (only short decisive games
    # have finished), spiking winrate and driving the PID to tighten regret
    # ~-0.008 against a phantom.
    #
    # NOT the mechanism: the `pkill -9 ray::` / `raylet` lines that used to
    # follow (now `stop_run_ray`, scoped to the driver's session). Measured
    # 2026-07-31 against /proc/<pid>/cmdline, ZERO of the four workers match
    # either pattern, and the intersection of `pgrep -f 'ray::'` with the worker
    # pids is empty. Killing the trial actor ORPHANS the workers rather than
    # killing them; what actually reached them was the 5s SIGTERM->SIGKILL in
    # tune/_utils.py::terminate_process, and with no handler installed that was
    # simply fatal. An earlier revision of this comment asserted the pkill
    # mechanism -- it was wrong, and the second pass at the end of stop() exists
    # because of it.
    #
    # Signalling the workers directly lets their SIGTERM handler run the same
    # suspend path a reco restart-key change already uses. Games land in
    # <worker>/selfplay_resume/ and the next session picks them up.
    #
    # The wait is over the pid list captured ONCE, never a re-run of pgrep: the
    # driver's revive_dead_selfplay_processes() (distributed_runtime.py) relaunches
    # a worker that exits mid-iteration, so a `pgrep`-until-empty loop would never
    # converge — it would burn the whole grace period and then report a false
    # "still alive" warning. A revived worker is seconds old and has nothing in
    # flight worth suspending, so it is not worth waiting for HERE — but it is
    # NOT free: it reuses the dead worker's worker_index and therefore its
    # work_dir, so once it reaches a session (~60s) it claims-by-rename the very
    # selfplay_resume/ files this drain just banked. The second pass at the end
    # of stop() is what stops that, since nothing above kills it.
    local grace="${CAE_STOP_GRACE_SECONDS:-90}"
    # Seconds actually slept per 2-second drain poll, read once here for both
    # passes. Unset (or empty) is the production 2; only tests set it, to run
    # the real loops quickly. Only `sleep` reads it: the integer `waited`/`owait`
    # accounting is unchanged, so both graces are counted in POLLS and the real
    # grace is grace*dpoll/2. That is why the range is closed: 0.5 (what the
    # tests use, a quarter of the grace) to 2 (production). Anything else --
    # malformed (which `sleep` could reject, aborting stop() under `set -e`),
    # zero or tiny (which would collapse a 90s drain and SIGKILL workers
    # mid-suspend) or above 2 (one poll of days) -- is refused loudly for 2.
    # A value equal to 2 (`2.0`, `02`) runs as exactly 2; any other accepted
    # value prints a NOTE, so a shortened grace is never silent.
    local dpoll="${CAE_DRAIN_POLL_SLEEP:-2}" dpoll_ms=-1 dpoll_i dpoll_f
    case "$dpoll" in
        *[!0-9.]*|*.*.*|.) ;;
        *)
            dpoll_i="${dpoll%%.*}"
            dpoll_f=""
            case "$dpoll" in *.*) dpoll_f="${dpoll#*.}" ;; esac
            if [ "${#dpoll_i}" -le 3 ] && [ "${#dpoll_f}" -le 3 ]; then
                dpoll_f="${dpoll_f}000"
                dpoll_ms=$(( 10#${dpoll_i:-0} * 1000 + 10#${dpoll_f:0:3} ))
            fi ;;
    esac
    if [ "$dpoll_ms" -eq 2000 ]; then
        dpoll=2
    elif [ "$dpoll_ms" -ge 500 ] && [ "$dpoll_ms" -lt 2000 ]; then
        echo "NOTE: CAE_DRAIN_POLL_SLEEP=$dpoll: graces are counted in 2s polls," \
             "so each real grace is grace x $dpoll/2 seconds" >&2 || true
    else
        echo "WARNING: ignoring CAE_DRAIN_POLL_SLEEP='$dpoll' (need a number from" \
             "0.5 to 2); polling every 2s" >&2 || true
        dpoll=2
    fi  # dpoll: end
    # ONE definition, used by both drain passes. Duplicating the literal is how
    # this PR's own founding defect recurs: the second pass sits outside the
    # range tests/test_train_sh_worker_drain.py extracts, so a pattern edit
    # applied to one copy and not the other would leave the suite green while
    # silently reopening the orphan race. `test_the_worker_pattern_is_defined_once`
    # pins that. `--` is REQUIRED: the pattern begins with `-m`.
    #
    # -f is required (the module name is an argument, not the comm); the pattern
    # cannot match this script because it never appears in our own argv. Anchored
    # on `-m ... ( |$)` so it cannot also catch `chess_anti_engine.worker_pool`,
    # `.worker_config` or `.worker_buffer`. Verified 2026-07-31 against the live
    # run: anchored and unanchored select the identical four worker pids.
    local wpat='-m chess_anti_engine\.worker( |$)'
    local wpids
    wpids=$(pgrep -f -- "$wpat" 2>/dev/null || true)
    if [ -n "$wpids" ]; then
        echo "Draining selfplay workers (grace ${grace}s): $(echo "$wpids" | tr '\n' ' ')"
        # Snapshot each worker's --log-file and its CURRENT LENGTH before we
        # signal anything. The evidence that a worker banked its games is the
        # worker's OWN line
        #     selfplay resume: suspended games=N records=M ...
        # and that string is also emitted by every in-session reco restart, so
        # a naive grep of the whole log would find an hours-old line and read
        # it as proof that THIS drain worked. Recording the byte offset first
        # means we only ever read what this drain produced. (Same trap as the
        # negative-log checks elsewhere: a stale success line is worse than no
        # line at all.)
        #
        # EVERY write below is guarded. Unguarded, `wc -c < "$logf" > ...` is
        # the LAST command of this loop body, and under this file's `set -e` a
        # failure there exits the shell immediately -- BEFORE `kill -TERM
        # $wpids`, before the driver is signalled, before `ray stop`. The
        # operator would see the "Draining" line, an errno and exit 1, with
        # training still running and the pidfile intact. Trigger is ENOSPC or
        # EROFS on /tmp, which is where the ray session artifacts and
        # /tmp/chess_training.log live -- the one filesystem here with a
        # documented growth-leak history. A snapshot that cannot be taken must
        # cost us the EVIDENCE, never the teardown.
        local dstate w logf
        dstate=$(mktemp -d) || dstate=""
        if [ -n "$dstate" ]; then
            # Backstop cleanup. The explicit `rm -rf` lives in the verdict
            # block at the END of stop(), so anything that exits in between
            # leaks the dir, and /tmp here has a documented growth-leak
            # history. Expanded NOW rather than deferred: by the time an EXIT
            # trap fires, `$dstate` is a `local` that is out of scope.
            trap "rm -rf '$dstate'" EXIT
            for w in $wpids; do
                # `--log-file` and its value are always distinct argv elements:
                # distributed_runtime.py:863 appends them as two list items and
                # `Popen` gets a LIST, so no shell splits or joins them and
                # `--log-file=X` cannot occur. If it were ever the LAST element,
                # `getline` fails at EOF and awk re-prints `--log-file`, which
                # then fails the `[ -f ]` below and degrades to could-not-verify
                # — wrong-but-loud, which is the acceptable direction here.
                logf=$(tr '\0' '\n' < "/proc/$w/cmdline" 2>/dev/null \
                       | awk '/^--log-file$/{getline; print; exit}') || logf=""
                if [ -z "$logf" ]; then
                    # No --log-file in argv. worker.py defaults it to None and
                    # every volunteer launch documented in README.md omits it,
                    # so this is reachable in normal use. There is no evidence
                    # to read: that is a THIRD state, not a loss.
                    printf '%s\n' "no --log-file in its argv" \
                        > "$dstate/$w.why" || true
                elif [ ! -f "$logf" ]; then
                    printf '%s\n' "log file does not exist: $logf" \
                        > "$dstate/$w.why" || true
                elif ! { printf '%s\n' "$logf" > "$dstate/$w.log" \
                         && wc -c < "$logf" > "$dstate/$w.off"; }; then
                    rm -f "$dstate/$w.log" "$dstate/$w.off" 2>/dev/null || true
                    printf '%s\n' "offset capture failed (disk full?)" \
                        > "$dstate/$w.why" || true
                fi
            done
        fi
        # shellcheck disable=SC2086
        kill -TERM $wpids 2>/dev/null || true
        local waited=0 alive w
        alive="$wpids"
        while [ "$waited" -lt "$grace" ] && [ -n "$alive" ]; do
            sleep "$dpoll"
            waited=$((waited + 2))
            alive=""
            for w in $wpids; do
                # `if`, not `kill -0 ... && ...`. Measured 2026-07-31 against the
                # `set -e` at the top of this file: the && form itself is exempt
                # (it is an AND-list), but it leaves the for-loop's status
                # non-zero on the SUCCESS path — every worker gone — and a
                # for-loop that ends a function DOES abort under set -e. Today
                # that is only latent, because `echo "Stopping PID ..."` follows
                # this block; it becomes a live bug the moment the block moves or
                # something is appended after it, and it would fail in the one
                # case that matters (a clean drain).
                if kill -0 "$w" 2>/dev/null; then
                    alive="$alive $w"
                fi
            done
        done
        # NO VERDICT HERE. The orphan pass at the end of stop() sends a SECOND
        # SIGTERM and waits again, so a worker that has banked nothing by now
        # may still bank; judging it here would be judging before the last
        # chance. All this pass reports is what it did.
        if [ -n "$alive" ]; then
            echo "  still running after ${grace}s:${alive}" \
                 "(verdict deferred until after the orphan pass)"
        else
            echo "  all workers exited within ${waited}s"
        fi
    fi

    echo "Stopping PID $pid ..."
    kill "$pid" 2>/dev/null || true
    # The driver still gets a short grace; the expensive drain already happened.
    local dwait=0
    while [ "$dwait" -lt 15 ] && kill -0 "$pid" 2>/dev/null; do
        sleep 1
        dwait=$((dwait + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "Force killing ..."
        kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PIDFILE"
    stop_run_ray "$pid"

    # ── Second drain pass: ORPHANS ───────────────────────────────────────────
    # Nothing above kills a worker. Verified 2026-07-31 against
    # /proc/<pid>/cmdline: no worker matches `ray::` or `raylet`, and the
    # intersection of `pgrep -f 'ray::'` with the worker pids is empty. Workers
    # are subprocess grandchildren, so tearing down ray ORPHANS any that the
    # first pass did not already drain -- including one the driver revived
    # DURING that pass, which reuses the dead worker's work_dir and would
    # otherwise reach a session in ~60s and claim-by-rename the selfplay_resume/
    # files we just banked.
    #
    # These get the same graceful SIGTERM: a survivor of the first pass may be
    # mid-suspend, and a revived one has a (small) table of its own. Only then
    # SIGKILL, so a hung worker cannot wedge `stop`.
    local orphans
    orphans=$(pgrep -f -- "$wpat" 2>/dev/null || true)
    if [ -n "$orphans" ]; then
        echo "Draining orphaned workers: $(echo "$orphans" | tr '\n' ' ')"
        # shellcheck disable=SC2086
        kill -TERM $orphans 2>/dev/null || true
        local owait=0 oalive="$orphans" o
        while [ "$owait" -lt "${CAE_ORPHAN_GRACE_SECONDS:-30}" ] && [ -n "$oalive" ]; do
            sleep "$dpoll"
            owait=$((owait + 2))
            oalive=""
            for o in $orphans; do
                if kill -0 "$o" 2>/dev/null; then
                    oalive="$oalive $o"
                fi
            done
        done
        if [ -n "$oalive" ]; then
            echo "Force killing orphaned workers:$oalive"
            # shellcheck disable=SC2086
            kill -9 $oalive 2>/dev/null || true
        fi
    fi

    # ── Selfplay drain VERDICT ───────────────────────────────────────────────
    # Emitted HERE, after BOTH passes, because the orphan pass above sends a
    # second SIGTERM and waits CAE_ORPHAN_GRACE_SECONDS before SIGKILL: a
    # worker can bank its games ~10s after the first pass gave up on it. Not a
    # corner case — on 2026-07-31 worker_02 finished suspending with 4s of
    # margin on a 90s grace. Scope is $wpids, the workers that were running
    # when stop() began; an orphan the driver revived DURING teardown is
    # seconds old with nothing in flight, so it has no snapshot and nothing to
    # lose, and reporting on it would be noise.
    #
    # LIVENESS IS NOT EVIDENCE ABOUT DATA — IN EITHER DIRECTION.
    #
    # Until 2026-07-31 this called every still-running pid a discard. Measured
    # false for 2 of the 3 workers it named on the first real teardown: 02 and
    # 03 had each logged "exiting after suspend" BEFORE the 90s deadline and
    # banked 174 and 206 games; `kill -0` had merely caught them tearing down
    # their CUDA context.
    #
    # The first fix then made the mirror-image error: it required a worker to
    # still be ALIVE to call it a loss. The third pid in that same warning was
    # worker_00, which logged NO suspend line and NO "exiting after suspend" in
    # its whole session and really did drop ~24 games — and under that rule a
    # worker which dies having banked nothing prints "0 in-flight game(s)
    # suspended" and no warning at all. That is strictly worse: a noisy
    # true-positive traded for a silent false-negative, in the ONE case the
    # warning exists for. A worker being gone is not evidence that it banked.
    #
    # So: three states per worker, never two. The evidence is the worker's own
    # log, read only from the byte offset this drain recorded (that same
    # `suspended games=` string is emitted by every in-session reco restart, so
    # a whole-file grep would find an hours-old line and read it as proof THIS
    # drain worked).
    #
    #   banked  — suspend line(s) appended after this drain's offset, or
    #             "exiting after suspend" with nothing in flight to suspend
    #   lost    — the log was readable and records NOTHING from this drain
    #   unknown — we could not read a log at all. Say so. Do NOT fold it into
    #             either of the others: an operator must be able to tell "no
    #             games were lost" from "we cannot tell whether games were
    #             lost", and every earlier version of this code could not.
    #
    # ⚑ THE OFFSET SEPARATES TIME. IT DOES NOT SEPARATE IDENTITY.
    #
    # `revive_dead_selfplay_processes` relaunches with the SAME `worker_index`
    # (distributed_runtime.py:1253), `_launch_distributed_worker` rebuilds the
    # same `worker_artifact_root`/`worker.log` path (:722,:724), and
    # `logging.FileHandler` opens it in APPEND mode. The driver is not killed
    # until after this drain's first pass, so a worker that dies DURING the
    # grace period is revived into the very file we are reading — and its
    # replacement's lines land after our recorded offset. Reading them as the
    # dead worker's evidence would credit a fresh process's clean shutdown to
    # the process whose games were dropped: the same silent false-negative this
    # block exists to remove, arriving through a different door.
    #
    # NOT hypothetical. On the 2026-07-31 teardown analysed above,
    # worker_01/worker.log line 817 is a second `worker starting version=` at
    # 13:51:29 — stop() began 13:50:16, deadline 13:51:46. It did no damage
    # only because that replacement was SIGKILLed while still importing.
    #
    # Every launch logs `worker starting version=` (worker.py:669) before it
    # can log anything else, and the shared log file is the only channel we
    # have, so that line is both the available and the correct discriminator:
    # truncate the evidence there. Seeing it before any suspend line means the
    # original died and was replaced having recorded nothing — a LOSS, not an
    # absence of information.
    #
    # KNOWN FALSE ALARM, in the loud direction: a worker revived in the ~10-30s
    # BEFORE stop() is already in $wpids (the process exists from execve) but has
    # not reached worker.py:669 yet, because workers spend that window in
    # module-level imports. Its OWN start marker then lands after our offset, the
    # evidence truncates to empty, and it is reported "died and was REPLACED
    # mid-drain having recorded nothing" — although it had nothing in flight to
    # lose and the predecessor's loss happened before this drain. Check the
    # named worker's log for a start marker with no preceding session if a
    # REPLACED warning looks implausible. Left as-is deliberately: over-warning
    # is the safe direction here, and the silent false-negative this block
    # replaced fired on 2 of 3 workers every teardown.
    if [ -n "$wpids" ]; then
        local banked total=0 lost="" unknown="" why evidence failed graceful replaced
        for w in $wpids; do
            banked=0
            evidence=""
            why=""
            failed=""
            graceful=""
            replaced=""
            if [ -z "$dstate" ]; then
                why="no snapshot dir (mktemp -d failed)"
            elif [ -s "$dstate/$w.why" ]; then
                why=$(cat "$dstate/$w.why")
            elif [ ! -s "$dstate/$w.log" ] || [ ! -s "$dstate/$w.off" ]; then
                why="log offset was not captured"
            else
                logf=$(cat "$dstate/$w.log")
                if [ ! -f "$logf" ]; then
                    why="log disappeared during teardown: $logf"
                else
                    evidence=$(tail -c "+$(( $(cat "$dstate/$w.off") + 1 ))" \
                                    "$logf" 2>/dev/null || true)
                    if printf '%s\n' "$evidence" \
                       | grep -q 'worker starting version='; then
                        replaced=1
                    fi
                    # Drop everything from the replacement's first line on.
                    evidence=$(printf '%s\n' "$evidence" \
                               | awk '/worker starting version=/{exit} {print}')
                    banked=$(printf '%s\n' "$evidence" \
                             | grep -oE 'suspended games=[0-9]+' \
                             | sed 's/.*=//' \
                             | awk '{s += $1} END {print s + 0}')
                    if printf '%s\n' "$evidence" \
                       | grep -q 'suspend failed; games abandoned'; then
                        failed=1
                    fi
                    if printf '%s\n' "$evidence" \
                       | grep -q 'exiting after suspend'; then
                        graceful=1
                    fi
                fi
            fi
            case "${banked:-0}" in ''|*[!0-9]*) banked=0 ;; esac
            total=$((total + banked))
            if [ -n "$why" ]; then
                unknown="$unknown $w"
                echo "  worker $w: COULD NOT VERIFY (${why})"
            elif [ -n "$failed" ]; then
                # Partial success is still a loss: worker.py logs this from the
                # blanket handler around the suspend, after which the remaining
                # games are abandoned.
                lost="$lost $w"
                echo "  worker $w: suspend FAILED after ${banked} game(s);" \
                     "the rest were abandoned"
            elif [ "$banked" -gt 0 ]; then
                echo "  worker $w: suspended ${banked} in-flight game(s)"
            elif [ -n "$graceful" ]; then
                # It reached the graceful exit point with nothing to suspend —
                # a worker between sessions. Counting that as data loss is the
                # same defect as the one being fixed, one layer down. Read from
                # the TRUNCATED evidence, so a replacement's graceful exit can
                # never be credited here.
                echo "  worker $w: exited cleanly with no games in flight"
            elif [ -n "$replaced" ]; then
                lost="$lost $w"
                echo "  worker $w: died and was REPLACED mid-drain having" \
                     "recorded nothing"
            else
                lost="$lost $w"
                echo "  worker $w: NO suspend recorded"
            fi
        done
        # `if`, not `[ ... ] && ...`: an AND-list whose left side is false
        # leaves a non-zero status, the same set -e footgun documented above.
        if [ -n "$dstate" ]; then rm -rf "$dstate" || true; trap - EXIT; fi
        if [ -n "$lost" ]; then
            echo "WARNING: worker(s) (${lost# }) recorded NOTHING this teardown;" \
                 "their in-flight games were DISCARDED." \
                 "Raise CAE_STOP_GRACE_SECONDS if this recurs."
        fi
        if [ -n "$unknown" ]; then
            echo "WARNING: COULD NOT VERIFY worker(s) (${unknown# });" \
                 "a clean drain and lost in-flight games look identical here."
        fi
        if [ -z "$lost" ] && [ -z "$unknown" ]; then
            echo "Selfplay drained cleanly: ${total} in-flight game(s) suspended."
        fi
    fi
    if [ "$dsid" != "$pid" ]; then
        echo "NOT fully stopped: the driver was not a session leader, so this run's Ray processes were" >&2
        echo "  not signalled. Find them read-only (ps -eo pid,sid,cmd | grep -E 'ray::|raylet|gcs_server')" >&2
        echo "  and stop the ones of this run by PID." >&2
        return 1
    fi
    echo "Stopped"
}

running() {
    [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null
}

status() {
    if running; then
        echo "Running (PID $(cat "$PIDFILE"))"
    else
        echo "Not running"
        rm -f "$PIDFILE"
    fi
}

salvage_export() {
    local top_n=3
    local out_dir=""
    local metric="opponent_strength"
    local copy_replay="--salvage-copy-replay"
    local dry_run=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --top-n) top_n="$2"; shift 2 ;;
            --out) out_dir="$2"; shift 2 ;;
            --metric) metric="$2"; shift 2 ;;
            --no-copy-replay) copy_replay="--no-salvage-copy-replay"; shift ;;
            --dry-run) dry_run="--salvage-dry-run"; shift ;;
            *) echo "Unknown salvage-export arg: $1"; return 1 ;;
        esac
    done

    local out_args=()
    [ -n "$out_dir" ] && out_args=(--salvage-out-dir "$out_dir")

    if [ -n "$dry_run" ]; then
        echo "Planning top-$top_n salvage seeds from $WORK_DIR (metric=$metric, dry-run)..."
    else
        echo "Exporting top-$top_n salvage seeds from $WORK_DIR (metric=$metric)..."
    fi
    PYTHONPATH=. python3 -m chess_anti_engine.run \
        --config "$CONFIG" --mode salvage \
        --work-dir "$WORK_DIR" \
        --salvage-top-n "$top_n" \
        --salvage-metric "$metric" \
        "${out_args[@]}" \
        "$copy_replay" \
        $dry_run
}

salvage_restart() {
    if [ $# -lt 1 ]; then
        echo "Usage: $0 salvage-restart POOL_DIR [--no-pid] [--no-optimizer] [--reinit-volatility] [--donor-config]"
        return 1
    fi
    local pool_dir="$1"; shift
    if [ ! -d "$pool_dir" ] || [ ! -f "$pool_dir/manifest.json" ]; then
        echo "Not a salvage pool: $pool_dir (missing manifest.json)"
        return 1
    fi
    # Ray trial workers run with cwd set to a per-trial tmp dir, so relative
    # paths break salvage loading. Resolve to absolute before passing to CLI.
    pool_dir="$(realpath "$pool_dir")"

    # Defaults: restore pid + full trainer, keep GPBT-sampled config, don't reinit volatility.
    local pid_flag="--salvage-restore-pid-state"
    local opt_flag="--salvage-restore-full-trainer-state"
    local donor_flag="--no-salvage-restore-donor-config"
    local volatility_flag="--no-salvage-reinit-volatility-heads"
    while [ $# -gt 0 ]; do
        case "$1" in
            --no-pid) pid_flag="--no-salvage-restore-pid-state"; shift ;;
            --no-optimizer) opt_flag="--no-salvage-restore-full-trainer-state"; shift ;;
            --reinit-volatility) volatility_flag="--salvage-reinit-volatility-heads"; shift ;;
            --donor-config) donor_flag="--salvage-restore-donor-config"; shift ;;
            *) echo "Unknown salvage-restart arg: $1"; return 1 ;;
        esac
    done

    # Gate before stop, as in restart_training: never take the job down for a
    # start that is already known to be refused.
    check_c_extensions || return 1
    stop
    start \
        --salvage-seed-pool-dir "$pool_dir" \
        "$pid_flag" "$opt_flag" "$donor_flag" "$volatility_flag"
}

_active_trial_dir() {
    ls -td "$WORK_DIR"/tune/train_trial_*/ 2>/dev/null | head -1 | sed 's:/$::'
}

_trial_replay_dir() {
    local trial_dir="$1"
    PYTHONPATH=. python3 - "$CONFIG" "$trial_dir" <<'PY'
import sys
from pathlib import Path

from chess_anti_engine.tune.replay_exchange import _trial_replay_shard_dir
from chess_anti_engine.utils import flatten_run_config_defaults, load_yaml_file

cfg = flatten_run_config_defaults(load_yaml_file(sys.argv[1]))
print(_trial_replay_shard_dir(config=cfg, trial_dir=Path(sys.argv[2])))
PY
}

best_save() (
    if [ $# -lt 1 ]; then
        echo "Usage: $0 best-save LABEL [--iter N]"
        return 1
    fi
    local label="$1"; shift
    local want_iter=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --iter) want_iter="$2"; shift 2 ;;
            *) echo "Unknown best-save arg: $1"; return 1 ;;
        esac
    done

    local trial_dir
    trial_dir="$(_active_trial_dir)"
    if [ -z "$trial_dir" ] || [ ! -d "$trial_dir" ]; then
        echo "No active trial dir under $WORK_DIR/tune/ (needed for replay-shard copy)"
        return 1
    fi
    # Snapshots live under AUTO_BEST_REGRET_DIR (cross-trial, survives Ray rotation).
    # best-save promotes one of those auto-saved rolling snapshots into a permanent
    # pool and additionally copies the current replay shards alongside.
    local best_src=""
    if [ -n "$want_iter" ]; then
        best_src="$(ls -d "$AUTO_BEST_REGRET_DIR"/regret_*_iter"$want_iter" 2>/dev/null | head -1)"
        if [ -z "$best_src" ]; then
            echo "No best_regret snapshot with iter=$want_iter in $AUTO_BEST_REGRET_DIR/"
            return 1
        fi
    else
        # Pick the lowest-regret entry (ls sort treats regret_0.xxxx_... lexicographically, which matches numeric for the 4-digit fixed format)
        best_src="$(ls -d "$AUTO_BEST_REGRET_DIR"/regret_* 2>/dev/null | sort | head -1)"
        if [ -z "$best_src" ]; then
            echo "No best_regret snapshots in $AUTO_BEST_REGRET_DIR/"
            return 1
        fi
    fi
    if [ ! -f "$best_src/trainer.pt" ]; then
        echo "Snapshot missing trainer.pt: $best_src"
        return 1
    fi

    local replay_src
    replay_src="$(_trial_replay_dir "$trial_dir")"

    local final_pool="$BEST_POOLS_DIR/$label"
    if [ -e "$final_pool" ]; then
        echo "Pool already exists: $final_pool (choose a different LABEL or rm it first)"
        return 1
    fi
    mkdir -p "$BEST_POOLS_DIR"
    local pool
    pool="$(mktemp -d "$BEST_POOLS_DIR/.best-save.XXXXXX")"
    # Keep construction hidden until complete, and remove only this invocation's
    # staging directory on copy, metadata, or manifest failure.
    trap 'rm -rf -- "$pool"' EXIT
    mkdir -p "$pool/seeds/slot_000"
    cp "$best_src/trainer.pt" "$pool/seeds/slot_000/trainer.pt"
    [ -f "$best_src/pid_state.json" ] && cp "$best_src/pid_state.json" "$pool/seeds/slot_000/pid_state.json"
    [ -f "$best_src/rng_state.json" ] && cp "$best_src/rng_state.json" "$pool/seeds/slot_000/rng_state.json"
    [ -f "$best_src/meta.json" ] && cp "$best_src/meta.json" "$pool/seeds/slot_000/meta.json"

    local shards_copied=0
    if [ -d "$replay_src" ]; then
        mkdir -p "$pool/seeds/slot_000/replay_shards"
        cp -r "$replay_src"/. "$pool/seeds/slot_000/replay_shards/"
        shards_copied="$(ls "$pool/seeds/slot_000/replay_shards/" 2>/dev/null | wc -l)"
    fi

    # Read meta.json fields for the manifest
    local regret="null" iter_v="null" winrate="null" opp_str="null"
    if [ -f "$best_src/meta.json" ]; then
        regret=$(python3 -c "import json; print(json.load(open('$best_src/meta.json')).get('regret','null'))")
        iter_v=$(python3 -c "import json; print(json.load(open('$best_src/meta.json')).get('iter','null'))")
        winrate=$(python3 -c "import json; print(json.load(open('$best_src/meta.json')).get('ema_winrate','null'))")
        opp_str=$(python3 -c "import json; print(json.load(open('$best_src/meta.json')).get('opp_strength_ema','null'))")
    fi

    python3 - <<PY
import json, time
from pathlib import Path
p = Path("$pool/manifest.json")
p.write_text(json.dumps({
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "label": "$label",
    "source_trial_dir": "$trial_dir",
    "source_best_regret_snapshot": "$best_src",
    "metric": "wdl_regret",
    "top_n": 1,
    "entries": [{
        "slot": 0,
        "metric": $([ "$regret" = "null" ] && echo "null" || echo "$regret"),
        "training_iteration": $([ "$iter_v" = "null" ] && echo "null" || echo "$iter_v"),
        "seed_dir": "seeds/slot_000",
        "copied_replay_shards": $shards_copied,
        "result_row": {
            "wdl_regret": $([ "$regret" = "null" ] && echo "null" || echo "$regret"),
            "pid_ema_winrate": $([ "$winrate" = "null" ] && echo "null" || echo "$winrate"),
            "opponent_strength": $([ "$opp_str" = "null" ] && echo "null" || echo "$opp_str")
        }
    }]
}, indent=2, sort_keys=True))
PY
    if ! mv -nT -- "$pool" "$final_pool"; then
        echo "Could not publish best pool: $final_pool" >&2
        return 1
    fi
    if [ -e "$pool" ]; then
        echo "Pool already exists: $final_pool (choose a different LABEL or rm it first)" >&2
        return 1
    fi
    trap - EXIT
    echo "Saved best pool: $final_pool"
    echo "  regret=$regret iter=$iter_v winrate=$winrate shards=$shards_copied"
    echo "Restore with: ./scripts/train.sh salvage-restart $final_pool"
)

best_list() {
    local any=0
    # Permanent pools (manually promoted via best-save).
    if [ -d "$BEST_POOLS_DIR" ]; then
        echo "=== $BEST_POOLS_DIR (permanent pools, with replay shards) ==="
        for pool in "$BEST_POOLS_DIR"/*/; do
            [ -d "$pool" ] || continue
            any=1
            local label size
            label="$(basename "$pool")"
            size="$(du -sh "$pool" 2>/dev/null | awk '{print $1}')"
            if [ -f "$pool/manifest.json" ]; then
                python3 - <<PY
import json
m = json.load(open("$pool/manifest.json"))
e = (m.get("entries") or [{}])[0]
regret = e.get("metric")
it = e.get("training_iteration")
shards = e.get("copied_replay_shards", 0)
rr = e.get("result_row") or {}
winrate = rr.get("pid_ema_winrate")
print(f"  regret={regret}  iter={it}  winrate={winrate}  shards={shards}")
PY
            else
                echo "  (no manifest.json)"
            fi
            printf '%-30s %s\n' "$label" "$size"
        done
    fi

    # Rolling auto-save (top-N lowest regret, written every iter, no replay).
    # Usable directly with salvage-restart; its manifest.json lists all slots.
    if [ -d "$AUTO_BEST_REGRET_DIR" ] && [ -f "$AUTO_BEST_REGRET_DIR/manifest.json" ]; then
        any=1
        local size
        size="$(du -sh "$AUTO_BEST_REGRET_DIR" 2>/dev/null | awk '{print $1}')"
        echo
        echo "=== $AUTO_BEST_REGRET_DIR (rolling top-N auto-save, no replay shards) ==="
        python3 - <<PY
import json
m = json.load(open("$AUTO_BEST_REGRET_DIR/manifest.json"))
for e in (m.get("entries") or []):
    regret = e.get("metric")
    it = e.get("training_iteration")
    rr = e.get("result_row") or {}
    winrate = rr.get("pid_ema_winrate")
    seed = e.get("seed_dir") or "?"
    print(f"  regret={regret}  iter={it}  winrate={winrate}  slot={seed}")
PY
        printf '%-30s %s\n' "(auto-save dir)" "$size"
    fi

    if [ "$any" = "0" ]; then
        echo "No pools under $BEST_POOLS_DIR or $AUTO_BEST_REGRET_DIR"
    fi
    return 0
}

case "${1:-status}" in
    start)            shift; start "$@" ;;
    stop)             stop ;;
    restart)          shift; restart_training "$@" ;;
    status)           status ;;
    log)              tail -f "$LOG" ;;
    salvage-export)   shift; salvage_export "$@" ;;
    salvage-restart)  shift; salvage_restart "$@" ;;
    best-save)        shift; best_save "$@" ;;
    best-list)        best_list ;;
    *) echo "Usage: $0 {start|stop|restart|status|log|salvage-export|salvage-restart|best-save|best-list}" ;;
esac
