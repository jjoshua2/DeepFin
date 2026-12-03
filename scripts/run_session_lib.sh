#!/bin/bash
# Process helpers shared by train.sh and recover_stall.sh: find THIS run's
# processes by session and identity, never by a pattern over the host's
# command lines (a bare `ray stop` / `pkill -f raylet` hits every Ray job on
# the host; #1675 review). Sourced, never executed.

# PIDs in session $1, never the calling shell or its ancestors. `train.sh
# start` launches the driver with `setsid`, so its PID is the session id of
# everything it spawns that does not call setsid itself: the Ray head
# ray.init() starts, every `ray::` worker, the trial's server, broker and
# selfplay workers. The session id survives the leader's death.
cae_session_pids() {
    local sid="$1" self=" $$ " q d st
    q=$$
    while [ "$q" -gt 1 ]; do
        q=$(sed 's/.*) //' "/proc/$q/stat" 2>/dev/null | cut -d' ' -f2) || break
        [ -n "$q" ] || break
        self="$self$q "
    done
    for d in /proc/[0-9]*; do
        case "$self" in *" ${d#/proc/} "*) continue ;; esac
        st=$(sed 's/.*) //' "$d/stat" 2>/dev/null) || continue
        # After the comm field: state ppid pgrp session ...
        if [ "$(echo "$st" | cut -d' ' -f4)" = "$sid" ]; then echo "${d#/proc/}"; fi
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
# checkout B's run.
cae_is_checkout_driver() {
    [ "$(readlink "/proc/$1/cwd" 2>/dev/null)" = "$2" ] || return 1
    cae_has_module "$1" chess_anti_engine.run
}

# True when session $1 still holds a chess_anti_engine process (server, broker,
# worker or driver): the proof that a dead driver's session is a run's.
cae_session_holds_run() {
    local p a
    for p in $(cae_session_pids "$1"); do
        a=$(tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline") || continue
        case "$a" in *"-m chess_anti_engine."*) return 0 ;; esac
    done
    return 1
}

# Session id of PID $1 (empty when it is gone).
cae_sid_of() { sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f4; }

# Alive chess_anti_engine.run drivers whose cwd is checkout root $1, never the caller.
cae_checkout_drivers() {
    local d p self=" $$ "
    for d in /proc/[0-9]*; do
        p=${d#/proc/}
        case "$self" in *" $p "*) continue ;; esac
        if cae_is_checkout_driver "$p" "$1"; then echo "$p"; fi
    done
}

# PIDs of a run's server, broker or selfplay workers by PARSED argv: the module
# (`-m chess_anti_engine.server.run_server|inference|worker`) AND an argument
# VALUE of --server-root/--password-file/--shared-cache-dir equal to, or under,
# one of the server roots given. A mention elsewhere in a command line never
# matches.
cae_server_root_pids() {
    local d p a=() i r m hit
    for d in /proc/[0-9]*; do
        p=${d#/proc/}
        mapfile -d '' -t a 2>/dev/null < "$d/cmdline" || continue
        hit=0
        for m in chess_anti_engine.server.run_server chess_anti_engine.inference chess_anti_engine.worker; do
            for ((i = 0; i + 1 < ${#a[@]}; i++)); do
                if [ "${a[i]}" = -m ] && [ "${a[i+1]}" = "$m" ]; then hit=1; fi
            done
        done
        [ "$hit" = 1 ] || continue
        for ((i = 0; i + 1 < ${#a[@]}; i++)); do
            case "${a[i]}" in --server-root|--password-file|--shared-cache-dir)
                for r in "$@"; do
                    case "${a[i+1]}" in "$r"|"$r"/*) echo "$p"; continue 3 ;; esac
                done ;;
            esac
        done
    done
}
