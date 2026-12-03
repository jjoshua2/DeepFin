#!/bin/bash
# Process helpers shared by train.sh and recover_stall.sh: find THIS run's
# processes by session and identity, never by a pattern over the host's
# command lines (a bare `ray stop` / `pkill -f raylet` hits every Ray job on
# the host; #1675 review). Sourced, never executed.
#
# FORK-FREE. Every helper uses bash builtins only (`read`, `mapfile`, `case`,
# `[ -ef ]`): a sed/cut/readlink per process made one pass over /proc cost
# ~0.8 s, and recovery made several. The list helpers read one snapshot of
# /proc (cae_snapshot); a caller that makes several decisions on the same
# process table takes it once with CAE_SNAP_HELD=1 (recover_stall.sh does),
# otherwise each list call takes a fresh one.

# Exit status of a recovery that refuses because a process in its way belongs
# to ANOTHER checkout's run (the shared pid file names that checkout's driver,
# or two checkouts share one server root). Distinct from the guard's 7 (an
# operator marker), so the watchdog can say which one it was.
CAE_NOT_THIS_RUN_EXIT=8

_CAE_US=$'\x1f'
CAE_SNAP_HELD=0

# Fields after the comm in /proc/$1/stat (state ppid pgrp session ...) into
# _CAE_STAT; false when the process is gone. The comm may hold ") ", so the
# split is at the LAST ") ".
_cae_stat() {
    local st
    { read -r st < "/proc/$1/stat"; } 2>/dev/null || return 1
    IFS=' ' read -r -a _CAE_STAT <<< "${st##*) }"
}

# " PID PPID ... 1 " for PID $1 (default: this shell) and every ancestor: never
# signalled. Pass "$BASHPID" so a `$(...)` subshell excludes itself too.
cae_self_and_ancestors() {
    local q="${1:-$$}" self=" "
    while [ -n "$q" ] && [ "$q" -gt 0 ]; do
        self="$self$q "
        [ "$q" -gt 1 ] && _cae_stat "$q" || break
        q="${_CAE_STAT[1]}"
    done
    case "$self" in *" $$ "*) ;; *) self="$self$$ " ;; esac
    echo "$self"
}

# One pass over /proc: CAE_SNAP_PIDS, and per PID its session (CAE_SNAP_SID),
# its start time (CAE_SNAP_START, stat field 22: a reused PID has another) and, for a process whose command line mentions chess_anti_engine at all, its
# argv joined as US-arg-US-arg-US (CAE_SNAP_ARGV, so `-m MOD` is the literal
# "<US>-m<US>MOD<US>"; empty for every other process). The prefilter is one
# `grep` over every cmdline: `mapfile` reads /proc byte by byte, ~10 ms a file.
cae_snapshot() {
    local d p a=() IFS="$_CAE_US"
    declare -A cand=()
    CAE_SNAP_PIDS=()
    declare -gA CAE_SNAP_SID=() CAE_SNAP_ARGV=() CAE_SNAP_START=()
    while IFS= read -r d; do
        d=${d#/proc/}; cand[${d%/cmdline}]=1
    done < <(grep -lsaF -e chess_anti_engine. /proc/[0-9]*/cmdline)
    for d in /proc/[0-9]*; do
        p=${d#/proc/}
        _cae_stat "$p" || continue
        CAE_SNAP_SID[$p]="${_CAE_STAT[3]}"
        CAE_SNAP_START[$p]="${_CAE_STAT[19]}"
        CAE_SNAP_ARGV[$p]=""
        if [ -n "${cand[$p]:-}" ]; then
            a=()
            mapfile -d '' -t a 2>/dev/null < "$d/cmdline" || true
            CAE_SNAP_ARGV[$p]="$_CAE_US${a[*]}$_CAE_US"
        fi
        CAE_SNAP_PIDS+=("$p")
    done
}

_cae_snap_ensure() { [ "$CAE_SNAP_HELD" = 1 ] || cae_snapshot; }

# PIDs in session $1, never the calling shell or its ancestors. `train.sh
# start` launches the driver with `setsid`, so its PID is the session id of
# everything it spawns that does not call setsid itself: the Ray head
# ray.init() starts, every `ray::` worker, the trial's server, broker and
# selfplay workers. The session id survives the leader's death.
cae_session_pids() {
    local sid="$1" p self
    self=$(cae_self_and_ancestors "$BASHPID")
    _cae_snap_ensure
    for p in "${CAE_SNAP_PIDS[@]}"; do
        case "$self" in *" $p "*) continue ;; esac
        if [ "${CAE_SNAP_SID[$p]}" = "$sid" ]; then echo "$p"; fi
    done
}

# True when PID $1's parsed argv holds the element "-m" followed by exactly $2.
cae_has_module() {
    local a=() i
    mapfile -d '' -t a 2>/dev/null < "/proc/$1/cmdline" || return 1
    for ((i = 0; i + 1 < ${#a[@]}; i++)); do
        if [ "${a[i]}" = -m ] && [ "${a[i+1]}" = "$2" ]; then return 0; fi
    done
    return 1
}

# True when PID $1 is a chess_anti_engine.run driver (module in parsed argv) whose cwd is $2 (the
# checkout root it was started from). /tmp/chess_training.pid is one path shared
# by every checkout, so without this a stop or recovery in checkout A signals
# checkout B's run. `-ef` compares the directories themselves (device and inode).
cae_is_checkout_driver() {
    [ "/proc/$1/cwd" -ef "$2" ] || return 1
    cae_has_module "$1" chess_anti_engine.run
}

# Start time of PID $1 (stat field 22, clock ticks since boot; empty when gone).
# PID + start time names one process: a reused PID has a later start time.
cae_start_of() { _cae_stat "$1" && echo "${_CAE_STAT[19]}"; return 0; }

# Session id of PID $1 (empty when it is gone).
cae_sid_of() { _cae_stat "$1" && echo "${_CAE_STAT[3]}"; return 0; }

# Alive chess_anti_engine.run drivers whose cwd is checkout root $1, never the caller.
cae_checkout_drivers() {
    local p self
    self=$(cae_self_and_ancestors "$BASHPID")
    _cae_snap_ensure
    for p in "${CAE_SNAP_PIDS[@]}"; do
        case "$self" in *" $p "*) continue ;; esac
        case "${CAE_SNAP_ARGV[$p]}" in
            *"$_CAE_US-m${_CAE_US}chess_anti_engine.run$_CAE_US"*)
                if [ "/proc/$p/cwd" -ef "$1" ]; then echo "$p"; fi ;;
        esac
    done
}

# PIDs of a run's server, broker or selfplay workers by PARSED argv: the module
# (`-m chess_anti_engine.server.run_server|inference|worker`) AND an argument
# VALUE of --server-root/--password-file/--shared-cache-dir equal to, or under,
# one of the server roots given. A mention elsewhere in a command line never
# matches.
cae_server_root_pids() {
    local p a r o
    _cae_snap_ensure
    for p in "${CAE_SNAP_PIDS[@]}"; do
        a="${CAE_SNAP_ARGV[$p]}"
        case "$a" in
            *"$_CAE_US-m${_CAE_US}chess_anti_engine.server.run_server$_CAE_US"*|\
            *"$_CAE_US-m${_CAE_US}chess_anti_engine.inference$_CAE_US"*|\
            *"$_CAE_US-m${_CAE_US}chess_anti_engine.worker$_CAE_US"*) ;;
            *) continue ;;
        esac
        for o in --server-root --password-file --shared-cache-dir; do
            for r in "$@"; do
                case "$a" in
                    *"$_CAE_US$o$_CAE_US$r$_CAE_US"*|*"$_CAE_US$o$_CAE_US$r/"*) echo "$p"; continue 3 ;;
                esac
            done
        done
    done
}

# The checkout whose run PID $1 belongs to, from the CAE_RUN_CHECKOUT entry that
# `train.sh start` puts in the DRIVER's environment only (never its own or the
# observers'). Every descendant inherits it: the Ray head and its workers, the
# trial's server, broker and selfplay workers, compile subprocesses, and it
# survives the driver's death and a re-parent to init. So does anything else
# started from inside the driver's process tree: it is treated as the run's.
# Empty when absent or unreadable (another uid's environ is not readable: such
# a process is never claimed by this tag).
cae_run_tag() {
    local e=() v
    mapfile -d '' -t e 2>/dev/null < "/proc/$1/environ" || return 0
    for v in "${e[@]}"; do
        case "$v" in CAE_RUN_CHECKOUT=*) echo "${v#CAE_RUN_CHECKOUT=}"; return 0 ;; esac
    done
}

# PIDs tagged as checkout $1's run (cae_run_tag), never the caller or its
# ancestors. One `grep` over every environ this uid can read (another uid's is
# unreadable, so never claimed); not from the snapshot, which would have to
# `mapfile` every environ.
cae_tagged_pids() {
    local d p self
    self=$(cae_self_and_ancestors "$BASHPID")
    while IFS= read -r d; do
        p=${d#/proc/}; p=${p%/environ}
        case "$self" in *" $p "*) continue ;; esac
        echo "$p"
    done < <(grep -lsazxF -e "CAE_RUN_CHECKOUT=$1" /proc/[0-9]*/environ)
}
