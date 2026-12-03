#!/bin/bash
# GPU-independent force-recovery from a wedged/stalled training stack.
#
# The WSL2 dxg vmbus wedge (see memory: wsl2-gpu-vmbus-wedge-signature) leaves
# the trainer PID ALIVE but every CUDA context blocked forever — no progress,
# no error. `train.sh stop` can't tear it down because `ray stop` itself needs
# the wedged GPU and hangs. The bridge only recovers once the wedged contexts
# are KILLED. So this script:
#   1. force-kills the whole stack with SIGKILL (NEVER ray stop — GPU-free),
#   2. waits for the GPU bridge to come back (poll nvidia-smi),
#   3. restarts via train.sh start (auto-resume from the last checkpoint).
#
# Invoked by watchdog_loop.sh on a confirmed STALLED verdict (90 min flat, PID
# alive, no pause.txt, no intentional-stop marker), or by hand.
#
# ⚑ THE OPERATOR-MARKER GUARD LIVES HERE, NOT IN THE CALLER. watchdog_loop.sh
# still tests the marker before it fires, but that guarded the WATCHDOG route
# only: the BY-HAND route this header invites — `./scripts/recover_stall.sh` —
# went straight to the SIGKILLs and then `train.sh start`, resurrecting a run an
# operator had deliberately stopped. "Idempotent-ish: safe to run when already
# down" (what this header used to promise) is exactly inverted when down is ON
# PURPOSE. The guard is now the first thing this script does, so every route
# through it consults the marker and no future caller can be written without
# the check. See scripts/intentional_stop_guard.sh.
#
# Override with --ignore-intentional-stop (alias: --force). It is loud, it names
# every marker it is ignoring, and it is never the default.
#
# ⚑ THE PAUSE SET IS NOT ONE FILE. The guard enumerates every marker the pause
# machinery itself honours — the tune dir scanned RECURSIVELY (root and
# per-trial markers, the same set `train_watchdog.find_pause_txt` walks) plus a
# `pause_file` configured in the live yaml. Checking only the root
# `runs/pbt2_small/tune/pause.txt` let a PER-TRIAL pause through and recovery
# SIGKILLed a deliberately parked run.
#
# RECOVER_ROOT / RECOVER_STOP_MARKER / RECOVER_TUNE_DIR / RECOVER_PAUSE_FILE /
# RECOVER_PIDFILE are TEST SEAMS (watchdog_loop.sh convention), not operator
# knobs: without them the guard could only be pinned by reading it, and
# exercising the teardown path in a test would kill the LIVE stack.
set -u

# Sourced BEFORE the cd, off $0, so the path does not depend on the CWD we are
# about to change. It defines a function and constants and does nothing else.
# ⚑ `|| exit 2` because this file has no `set -e`: a guard library that failed to
# load must stop the script, not leave it running with the guard undefined.
# shellcheck source=scripts/intentional_stop_guard.sh
. "$(cd "$(dirname "$0")" && pwd)/intentional_stop_guard.sh" || exit 2
# shellcheck source=scripts/run_session_lib.sh
. "$(cd "$(dirname "$0")" && pwd)/run_session_lib.sh" || exit 2

cd "${RECOVER_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}" || exit 2
LOG=scratchpad/recover_stall.log
STOP_MARKER="${RECOVER_STOP_MARKER:-$CAE_STOP_MARKER_DEFAULT}"
TUNE_DIR="${RECOVER_TUNE_DIR:-$CAE_TUNE_DIR_DEFAULT}"
PIDFILE="${RECOVER_PIDFILE:-/tmp/chess_training.pid}"
CONFIG="${TRAIN_CONFIG:-configs/pbt2_small.yaml}"
mkdir -p scratchpad
log(){ echo "$(date '+%m-%d %H:%M:%S') recover_stall: $*" | tee -a "$LOG"; }
# Recovery fails after the kill: `train.sh start` refused or failed, training
# is DOWN. Non-zero so the watchdog reports it rather than recording a
# recovery. Kept in step with watchdog_loop.sh (pinned by a test).
EXIT_RESTART_FAILED=9
# What the run was LAUNCHED with, as `train.sh start` recorded it (this
# checkout's file): the config it loaded and a forwarded --work-dir. The
# restart repeats exactly that; a bare start would resolve the default yaml's
# work dir, refuse on the TRAIN_WORK_DIR the observers inherited, and leave
# training down. Absent (a run started before the record existed): a bare
# start, as before.
LAUNCH_RECORD="${TRAIN_LAUNCH_RECORD:-scratchpad/train_launch.env}"
WD_ARG=""
if [ -f "$LAUNCH_RECORD" ]; then
    while IFS='=' read -r _k _v; do
        case "$_k" in
            config) [ -z "$_v" ] || CONFIG="$_v" ;;
            work_dir_arg) WD_ARG="$_v" ;;
        esac
    done < "$LAUNCH_RECORD"
fi

# ⚑ `tc.pause_file` IS A LIVE-YAML KEY, AND A FILESYSTEM SCAN CANNOT SEE IT.
# `_resolve_pause_marker_paths` honours it as a pause marker wherever it points,
# so a guard that only walked the tune dir would let a CONFIGURED pause through
# — a value the trainer accepts and the guard silently ignores, which is this
# repo's signature defect pointed at its own safety check.
#
# ⚑ NOT FAIL-CLOSED, ON PURPOSE, AND SAID OUT LOUD. This script exists to
# recover a wedged machine; refusing to run because pyyaml is unhappy would
# disable recovery for a reason unrelated to operator intent. A failed read logs
# a WARN and the filesystem scan (the load-bearing half) still runs. Explicit
# $RECOVER_PAUSE_FILE wins and skips the read entirely — that is the test seam
# and the operator escape hatch.
_read_pause_file='
import os, sys
from pathlib import Path
from chess_anti_engine.utils import flatten_run_config_defaults, load_yaml_file
cfg = flatten_run_config_defaults(load_yaml_file(Path(sys.argv[1])))
raw = str(cfg.get("pause_file") or "").strip()
print(os.path.expanduser(raw) if raw else "")
'
PAUSE_FILE="${RECOVER_PAUSE_FILE-}"
if [ -z "${RECOVER_PAUSE_FILE+set}" ]; then
    if ! PAUSE_FILE=$(PYTHONPATH=. python3 -c "$_read_pause_file" "$CONFIG" 2>/dev/null); then
        PAUSE_FILE=""
        log "WARN: could not read pause_file from $CONFIG — scanning $TUNE_DIR only"
    fi
fi
# `~` / `~/...` expand against $HOME, as `TrialConfig`'s normaliser does with
# `os.path.expanduser`. The yaml read above already expanded `~user`; anything
# still starting with `~` came from $RECOVER_PAUSE_FILE or names an unknown
# user (which the trainer refuses too). Both failure shapes refuse to run with
# a reason rather than dying on `set -u` or watching a literal `~...` path.
# Exit 2 (usage), not INTENTIONAL_STOP_EXIT: that status means "refused on a
# marker" and makes watchdog_loop.sh roll back its cooldown stamp, which a
# configuration error that will not fix itself must not do.
case "$PAUSE_FILE" in
    "~"|"~/"*)
        if [ -z "${HOME:-}" ]; then
            log "ERROR: pause_file '$PAUSE_FILE' needs \$HOME to expand and HOME is unset; refusing to run (set HOME or use an absolute path)"
            exit 2
        fi
        if [ "$PAUSE_FILE" = "~" ]; then
            PAUSE_FILE="$HOME"
        else
            PAUSE_FILE="$HOME/${PAUSE_FILE#\~/}"
        fi
        ;;
    "~"*)
        log "ERROR: pause_file '$PAUSE_FILE': a '~user' form is not expanded on this route (or names an unknown user, which the trainer refuses); use an absolute path. Refusing to run."
        exit 2
        ;;
esac
# A RELATIVE `pause_file` is REFUSED by the trainer at launch
# (`trial_config._optional_pause_file`): the only anchor the trial has is the
# per-session Ray staging dir, which no operator can reach, so no running trial
# can be watching one. It can still appear here (a live edit the reload skips
# as startup-only). Checking it under $TUNE_DIR costs nothing and can only make
# this guard MORE conservative, so do that -- and say the trainer ignores it.
case "$PAUSE_FILE" in
    ""|/*) ;;
    *)
        log "WARN: pause_file '$PAUSE_FILE' is relative; the trainer refuses relative paths at launch (use an absolute path). Checking $TUNE_DIR/$PAUSE_FILE conservatively."
        PAUSE_FILE="$TUNE_DIR/$PAUSE_FILE"
        ;;
esac
# A DIRECTORY is refused by the trainer at launch (any existing path is a
# marker, so it would pause forever). Keep it as a marker here -- this guard
# fails closed -- but say why it will keep refusing.
if [ -n "$PAUSE_FILE" ] && { [ "${PAUSE_FILE%/}" != "$PAUSE_FILE" ] || [ -d "$PAUSE_FILE" ]; }; then
    log "WARN: pause_file '$PAUSE_FILE' is a directory; the trainer refuses that at launch (a pause marker must be a file path), and this guard refuses while it exists. Fix the yaml."
fi

# ⚑ AN UNKNOWN ARGUMENT IS REJECTED, NOT IGNORED. A typo'd override
# (`--ignore-intentional_stop`) that silently fell through to the default would
# read to the operator as "the guard did not fire" and to this script as "no
# override was asked for" — the accept-then-ignore shape this repo keeps
# reproducing. Fail loudly on argv instead.
OVERRIDE=0
while [ $# -gt 0 ]; do
    case "$1" in
        # `--force` is the spelling 42e72d6cb shipped on the live branch; kept as
        # an alias so an operator's muscle memory does not hit a usage error in
        # the middle of an incident. Both mean the same thing and both are loud.
        --ignore-intentional-stop|--force) OVERRIDE=1; shift ;;
        *)
            echo "usage: $0 [--ignore-intentional-stop|--force]" >&2
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# BEFORE ANY KILL. The refusal must cost nothing, so it happens ahead of the
# SIGKILLs, the pidfile removal and the GPU-bridge wait.
#
# `pause_overridable=1`: this script restarts through `train.sh start`, whose
# `clear_pause_markers` renames every marker aside as `.cleared_<ts>`, so an
# overridden pause here is genuinely carried out rather than left to strand the
# new trial. `watchdog_pbt.sh` passes 0 for exactly the opposite reason.
#
# ⚑ `read -r` INTO AN ARRAY, NOT WORD-SPLITTING: a tune-dir path containing a
# space would otherwise split into two non-existent markers and the guard would
# see neither.
PAUSE_MARKERS=()
while IFS= read -r _m; do
    [ -n "$_m" ] && PAUSE_MARKERS+=("$_m")
done < <(cae_pause_markers "$TUNE_DIR" "$PAUSE_FILE")
intentional_stop_guard "$OVERRIDE" 1 log "$STOP_MARKER" ${PAUSE_MARKERS+"${PAUSE_MARKERS[@]}"} || exit $?

log "BEGIN force teardown (GPU-independent)"
# The guard above runs ONCE; the GPU wait below can last ~5 min. Remember the
# stop marker's state now, so a stop that arrives during the wait (train.sh
# stop, or the deploy checklist's stop block, touches it) is honoured before
# the restart instead of being raced (#1675 review).
stop_marker_state() { stat -c '%y' -- "$STOP_MARKER" 2>/dev/null || echo absent; }
STOP_AT_BEGIN=$(stop_marker_state)
# THIS run only, never by pattern and never by session alone: the old
# `pkill -9 -f` over chess_anti_engine.run / raylet / gcs_server / ... killed
# every checkout's run and every Ray job on the host, unattended, and a session
# id is no proof of ownership once its leader is gone (a dead terminal's session
# holds whatever was started from it; #1675 / #1690 reviews). A process is this
# run's only when it is INDIVIDUALLY identified as one of:
#   * a driver of THIS checkout (`-m chess_anti_engine.run` in parsed argv, cwd
#     = the checkout root): the pid file's, and any other one alive (a stale pid
#     file must not hide it);
#   * a member of the session such a driver LEADS while that driver is alive:
#     train.sh starts it with setsid, a PID is not reused while its process
#     lives, so every member descends from this driver;
#   * a process tagged CAE_RUN_CHECKOUT=<this checkout> in its environment:
#     train.sh puts the tag on the driver only and every descendant inherits it
#     (the Ray head and workers, server, broker, selfplay workers), so a dead
#     driver's orphans are still found, wherever they were re-parented;
#   * a server/broker/selfplay worker whose parsed argv names this run's server
#     root AND that is not another checkout's: tagged with this checkout, or
#     untagged (started before the tag existed) with cwd = this checkout (the
#     trial spawns them with cwd = the repo root) and not in a session led by
#     another checkout's live driver.
# Anything else on this run's server root belongs to another checkout (two
# checkouts sharing one server root, e.g. an absolute
# distributed_server_root_override in both yamls): REFUSE, before any kill —
# guessing would kill a live run, and restarting beside it would collide.
# A pid file naming ANOTHER checkout's live driver refuses too: the file is
# shared by every checkout. One naming a live process that is no driver at all
# is a stale file (a reused PID): logged and ignored.
#
# The server root is resolved exactly as the launch resolves it
# (harness._launch_distributed_server): the override through
# resolve_local_override_root against <work_dir>/tune, else <work_dir>/server
# (the work dir: the launch's forwarded --work-dir, else the yaml's).
_read_server_root='
import os, sys
from pathlib import Path
from chess_anti_engine.tune._utils import resolve_local_override_root
from chess_anti_engine.utils import flatten_run_config_defaults, load_yaml_file
cfg = flatten_run_config_defaults(load_yaml_file(Path(sys.argv[1])))
cli_wd = sys.argv[2] if len(sys.argv) > 2 else ""
work_dir = Path(os.path.realpath(cli_wd or str(cfg.get("work_dir") or "runs")))
root = str(cfg.get("distributed_server_root_override") or "").strip()
if root:
    print(os.path.realpath(resolve_local_override_root(raw_root=root, tune_work_dir=work_dir / "tune", suffix="server")))
else:
    print(work_dir / "server")
'
SERVER_ROOT="${RECOVER_SERVER_ROOT-}"
if [ -z "${RECOVER_SERVER_ROOT+set}" ]; then
    SERVER_ROOT=$(PYTHONPATH=. python3 -c "$_read_server_root" "$CONFIG" "$WD_ARG" 2>/dev/null) || SERVER_ROOT=""
    [ -n "$SERVER_ROOT" ] || log "WARN: could not read the server root from $CONFIG — untagged orphans on it cannot be found"
fi
CHECKOUT=$(pwd -P)
_in() { case " $2 " in *" $1 "*) return 0 ;; esac; return 1; }
PID=$(cat "$PIDFILE" 2>/dev/null || true)
DRIVERS=""     # verified drivers of this checkout
SWEEP=""       # sessions led by a live, verified driver of this checkout
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    if cae_is_checkout_driver "$PID" "$CHECKOUT"; then
        DRIVERS="$PID"
    elif cae_has_module "$PID" chess_anti_engine.run; then
        log "REFUSING (exit $CAE_NOT_THIS_RUN_EXIT): pidfile pid=$PID is a chess_anti_engine.run driver of another checkout (cwd=$(readlink "/proc/$PID/cwd" 2>/dev/null)); the pid file is shared by every checkout — nothing killed, not restarting. Stop that run from its own checkout first."
        exit "$CAE_NOT_THIS_RUN_EXIT"
    else
        log "stale pid file: pid=$PID is not a driver ($(tr '\0' ' ' 2>/dev/null < "/proc/$PID/cmdline" | cut -c1-120)); ignoring it"
    fi
fi
# One snapshot of the process table for every decision below (fork-free scans).
cae_snapshot
CAE_SNAP_HELD=1
for d in $(cae_checkout_drivers "$CHECKOUT"); do
    _in "$d" "$DRIVERS" || { DRIVERS="$DRIVERS $d"; log "driver pid=$d of this checkout is not the pid file's"; }
done
for d in $DRIVERS; do
    [ "$(cae_sid_of "$d")" = "$d" ] && SWEEP="$SWEEP $d"
done
TAGGED=$(cae_tagged_pids "$CHECKOUT")
# PID + start time identify a process; a PID reused between the decision and
# the kill has another start time. Snapshot PIDs carry theirs; the tag grep
# ran after the snapshot, so its new PIDs are stamped now.
declare -A START=()
for t in $TAGGED; do START[$t]="${CAE_SNAP_START[$t]:-$(cae_start_of "$t")}"; done
ORPHANS=""
FOREIGN=""
if [ -n "$SERVER_ROOT" ]; then
    for o in $(cae_server_root_pids "$SERVER_ROOT"); do
        t=$(cae_run_tag "$o"); s="${CAE_SNAP_SID[$o]}"
        if [ -n "$t" ]; then
            if [ "$t" = "$CHECKOUT" ]; then ORPHANS="$ORPHANS $o"; else FOREIGN="$FOREIGN pid=$o(tag=$t)"; fi
        elif _in "$s" "$SWEEP"; then
            ORPHANS="$ORPHANS $o"
        elif [ -n "$s" ] && cae_has_module "$s" chess_anti_engine.run && ! [ "/proc/$s/cwd" -ef "$CHECKOUT" ]; then
            FOREIGN="$FOREIGN pid=$o(session leader $s is a driver in $(readlink "/proc/$s/cwd" 2>/dev/null))"
        elif [ "/proc/$o/cwd" -ef "$CHECKOUT" ]; then
            ORPHANS="$ORPHANS $o"
        else
            FOREIGN="$FOREIGN pid=$o(cwd=$(readlink "/proc/$o/cwd" 2>/dev/null))"
        fi
    done
fi
if [ -n "$FOREIGN" ]; then
    log "REFUSING (exit $CAE_NOT_THIS_RUN_EXIT): processes on this run's server root $SERVER_ROOT belong to another checkout:$FOREIGN — two checkouts share one server root (distributed_server_root_override in $CONFIG?). Nothing killed, not restarting: give each checkout its own server root, or stop the other run from its own checkout, then recover by hand."
    exit "$CAE_NOT_THIS_RUN_EXIT"
fi
VICTIMS="$DRIVERS $ORPHANS $TAGGED"
for s in $SWEEP; do VICTIMS="$VICTIMS $(cae_session_pids "$s")"; done
# shellcheck disable=SC2086
VICTIMS=$(echo $VICTIMS | tr ' ' '\n' | sort -un | tr '\n' ' ')
# SIGKILL each victim only if it is still the process that was identified.
kill_same() {
    local v want now killed="" moved=""
    for v in "$@"; do
        want="${START[$v]:-${CAE_SNAP_START[$v]:-}}"
        now=$(cae_start_of "$v")
        if [ -n "$want" ] && [ "$now" = "$want" ]; then
            kill -9 "$v" 2>/dev/null && killed="$killed $v"
        elif [ -n "$now" ]; then
            moved="$moved $v"
        fi
    done
    [ -z "$moved" ] || log "not killed (PID now names another process): pids=[${moved# }]"
    KILLED="$KILLED$killed"
}
KILLED=""
if [ -n "${VICTIMS// /}" ]; then
    # shellcheck disable=SC2086
    kill_same $VICTIMS
    # shellcheck disable=SC2086
    log "killed this run's processes: drivers=[$(echo $DRIVERS)] sessions=[$(echo $SWEEP)] pids=[$(echo $KILLED)]"
else
    log "no process of this run found to kill"
fi
CAE_SNAP_HELD=0
# A tagged process forked after the tag scan escaped it: rescan until none is
# left, at most 3 more passes, then say what remains.
for _pass in 1 2 3; do
    LATE=$(cae_tagged_pids "$CHECKOUT")
    [ -n "$LATE" ] || break
    START=()
    for t in $LATE; do START[$t]=$(cae_start_of "$t"); done
    before="$KILLED"; KILLED=""
    # shellcheck disable=SC2086
    kill_same $LATE
    # shellcheck disable=SC2086
    log "pass $_pass: killed tagged processes that appeared after the scan: pids=[$(echo $KILLED)]"
    KILLED="$before$KILLED"
    sleep 0.2
done
LATE=$(cae_tagged_pids "$CHECKOUT")
# shellcheck disable=SC2086
[ -z "$LATE" ] || log "WARN: tagged processes of this run still alive after 3 rescans: pids=[$(echo $LATE)]"
VICTIMS="$VICTIMS $KILLED"
# A dead pid-file driver's session is NOT swept (its id is no proof of what is
# in it now); say what is left in it, so an untagged leftover is visible.
if [ -n "$PID" ] && [ ! -e "/proc/$PID" ]; then
    LEFT=""
    for p in $(cae_session_pids "$PID"); do _in "$p" "$VICTIMS" || LEFT="$LEFT $p"; done
    [ -z "$LEFT" ] || log "pid file's driver pid=$PID is gone; its session still holds pids=[${LEFT# }], not individually identified as this run's — left alone"
fi
rm -f "$PIDFILE"
# ⚑ ONLY AN OVERRIDDEN RUN DELETES A PAUSE MARKER, AND IT DELETES THE WHOLE SET.
# On the ordinary path the guard above already proved no pause marker existed, so
# anything here now appeared in the last few seconds and belongs to a window that
# is just opening — deleting it leaves that window believing it holds a marker
# that is gone. This is NOT the only thing that clears one: `train.sh start`
# moves stale pause markers aside (clear_pause_markers) further down the same
# restart, so a marker that races us is still handled — just by the path that
# knows how to say so.
#
# ⚑ RE-ENUMERATED, NOT REPLAYED FROM $PAUSE_MARKERS. The teardown above takes
# time; the set is re-read so a per-trial marker written during it is cleared
# too. Removing only the root marker — which is what this line used to do — is
# what left a per-trial pause holding the restarted trial.
#
# ⚑ `rm -f`, NEVER `rm -rf`. Every path here comes from a `find`, and a
# recursive delete driven by a glob is the one mistake that is not undoable. A
# marker that is somehow a non-empty DIRECTORY fails loudly and stays — the
# restart then parks, which is recoverable; a recursive delete is not.
if [ "$OVERRIDE" = 1 ]; then
    while IFS= read -r _m; do
        [ -n "$_m" ] || continue
        if rm -f -- "$_m" 2>/dev/null && ! cae_marker_exists "$_m"; then
            log "override: removed pause marker $_m"
        else
            log "override: WARN could not remove pause marker $_m — the restarted trial may park on it"
        fi
    done < <(cae_pause_markers "$TUNE_DIR" "$PAUSE_FILE")
fi

# Wait for the GPU bridge: once the wedged contexts die, dxg recovers on its own.
BACK=0
for i in $(seq 1 30); do
    if timeout 12 nvidia-smi -L >/dev/null 2>&1; then
        log "GPU bridge responsive after check #$i"; BACK=1; break
    fi
    sleep 10
done
[ "$BACK" = 1 ] || log "WARN: GPU bridge still unresponsive after ~5min — starting anyway (start will surface it)"

# A marker that is new or re-touched since BEGIN is a stop issued during this
# recovery: refuse, even under the override (which only covered the marker
# that existed when it was given).
if [ "$(stop_marker_state)" != "$STOP_AT_BEGIN" ] || { [ "$OVERRIDE" = 0 ] && [ "$STOP_AT_BEGIN" != absent ]; }; then
    log "REFUSING (exit $INTENTIONAL_STOP_EXIT): intentional stop marker $STOP_MARKER appeared or changed during recovery — not restarting"
    exit "$INTENTIONAL_STOP_EXIT"
fi
START_ARGS=(--config "$CONFIG")
[ -z "$WD_ARG" ] || START_ARGS+=(--work-dir "$WD_ARG")
log "restarting via train.sh start ${START_ARGS[*]} (auto-resume)"
./scripts/train.sh start "${START_ARGS[@]}" >>"$LOG" 2>&1
rc=$?
if [ "$rc" != 0 ]; then
    log "FAILED (exit $EXIT_RESTART_FAILED): train.sh start ${START_ARGS[*]} exited $rc after the teardown — training is DOWN; see its output above in $LOG"
    exit "$EXIT_RESTART_FAILED"
fi
log "END (train.sh start returned 0)"
