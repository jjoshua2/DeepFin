#!/bin/bash
# Training-health watchdog loop (managed by scripts/train.sh; runs forever).
#
# Every $WATCHDOG_EVERY seconds runs scripts/train_watchdog.py (detect-and-
# report). EVERY check appends to $LOGF — that stays the complete record.
# $ALERTF gets a line only on a STATE TRANSITION into a non-OK state, and only
# while the intentional-stop marker is absent (touched by `train.sh stop`,
# removed by `train.sh start`), so deliberately stopping training doesn't page.
#
# TRANSITION-ONLY, added 2026-08-08. The outage that day appended 27 identical
# STOPPED lines across 4h32m and nobody read any of them. Repeating yourself
# every 10 minutes trains the reader to ignore the file; one line per episode
# means every line in $ALERTF is news. $WATCHDOG_NOTIFY_CMD (optional) is
# invoked on the same transitions, fail-soft.
#
# A dead PID now reports CRASHED (no marker) vs STOPPED (marker present), so
# the log distinguishes "it died" from "the operator stopped it" — the
# distinction whose absence made that outage invisible.
#
# AUTO-RECOVERY (WATCHDOG_AUTO_RECOVER=1, default on): on a confirmed STALLED
# verdict (exit 3 = 90 min flat, PID ALIVE, no pause.txt, no intentional-stop
# marker) the loop runs scripts/recover_stall.sh — a GPU-independent force
# teardown + GPU-bridge wait + train.sh start. This is the recurring WSL2 dxg
# vmbus wedge (memory: wsl2-gpu-vmbus-wedge-signature): the trainer wedges alive
# and `train.sh stop` can't help because ray stop needs the dead GPU.
#
# ABANDONED-PAUSE RECOVERY (exit 6, added 2026-08-09 with scripts/pause_window.sh;
# 5 is CRASHED, taken by #371 -- see EXIT_PAUSE_ABANDONED below).
# A held pause.txt makes the stall path structurally unreachable: `decide()`
# returns PAUSED-HELD whenever the loop is flat AND a marker exists, and STALLED
# requires no marker — so a wrapper that dies holding one parks production until
# a human notices, and no amount of waiting turns it into an exit 3. The nightly
# pause window makes that failure a live possibility rather than a thought
# experiment, so the watchdog now separates the two cases and this loop clears
# ONLY the recoverable one. Deliberately NOT recover_stall.sh: nothing is
# wedged, so SIGKILLing a healthy stack to delete one file would be the more
# destructive fix. The marker is removed and the trial resumes at its next
# `pause_poll_seconds`.
#
# Guards that keep this from fighting the operator or flapping:
#   * ONLY STALLED (exit 3) triggers the force-recovery — STOPPED (exit 1, PID
#     gone) never does, so a manual `kill` / deliberate stop is left alone.
#   * Only a marker that NAMES ITS OWNER (`pid=`, written by pause_window.sh)
#     can be cleared, and the removal re-checks that here rather than trusting
#     the parsed verdict line — an operator's graceful_restart.py marker carries
#     no pid and must outlive any bound we could pick.
#   * The intentional-stop marker suppresses recovery entirely.
#   * Anti-flap: after a recovery, refuse to auto-recover again for
#     $RECOVER_COOLDOWN_S (default 2h) — a re-stall that soon means restart isn't
#     fixing it, so escalate to $ALERTF for a human instead of loop-restarting.
#   * WATCHDOG_AUTO_RECOVER=0 disables recovery (revert to detect-only).
#
# Optional: WATCHDOG_NOTIFY_CMD is invoked with the status line on each
# unsuppressed non-OK TRANSITION (fail-soft, invoked here — NOT via
# train_watchdog.py --notify-cmd, which fires on every check and would
# reintroduce exactly the per-poll spam this loop now suppresses).
#
# THE DEDUPE MUST NEVER BE ABLE TO SILENCE THE ALERTER. De-duplicating is one
# `!=` away from muting, so two properties are load-bearing and both are tested:
#   * The dedupe key is armed ONLY after the append to $ALERTF succeeds, so an
#     undelivered alert is retried rather than deduped away.
#   * Output the watchdog was never supposed to emit (empty — it was SIGKILLed;
#     or a traceback) gets a SYNTHESIZED state, so it can neither collide with
#     the empty initial key nor build a multi-line one. A broken watchdog is the
#     loudest case, not the quietest.
set -u
# WATCHDOG_ROOT / WATCHDOG_MAX_ITERS and the four path overrides below are TEST
# SEAMS, not operator knobs (same convention as ratchet_common.sh). Without them
# the transition-only alerter — the whole point of this file — could only be
# pinned by reading it, and "reads correct" is exactly how the 27-identical-lines
# behaviour survived in the first place.
cd "${WATCHDOG_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}" || exit 2
MARKER="${WATCHDOG_MARKER:-/tmp/chess_training.intentional_stop}"
LOGF="${WATCHDOG_LOGF:-scratchpad/watchdog.log}"
ALERTF="${WATCHDOG_ALERTF:-scratchpad/watchdog_alerts.log}"
STATEF="${WATCHDOG_STATEF:-/tmp/chess_watchdog_state.json}"
RECOVER_STAMP="${WATCHDOG_RECOVER_STAMP:-/tmp/chess_watchdog_last_recover}"
# Holds the rc while the last recovery attempt ended in rc=8 (another
# checkout's run in the way) or rc=9 (its restart refused or failed): the
# cooldown that follows is not a "re-stall after a recovery", its alert shares
# the outcome's dedupe key (one per incident), and a retry does not alert FIRING
# again. Cleared by an attempt with any other outcome, and by an OK poll (which
# also drops the stamp: no recovery happened to cool down from).
RECOVER_LAST_REFUSAL_F="$RECOVER_STAMP.last_refusal"
MAX_ITERS="${WATCHDOG_MAX_ITERS:-0}"   # 0 = run forever (production)
WATCHDOG_EVERY="${WATCHDOG_EVERY:-600}"
AUTO_RECOVER="${WATCHDOG_AUTO_RECOVER:-1}"
RECOVER_COOLDOWN_S="${RECOVER_COOLDOWN_S:-7200}"
EXIT_STALLED=3
# ⚑ 6, NOT 5: origin/main already spends 5 on CRASHED (#371). Kept in step with
# train_watchdog.py's EXIT_PAUSE_ABANDONED, and there is no --once here because
# main's WATCHDOG_MAX_ITERS already provides the same seam.
EXIT_PAUSE_ABANDONED=6
# recover_stall.sh's fail-closed refusal ("an operator marker is present"). Kept
# in step with INTENTIONAL_STOP_EXIT in scripts/intentional_stop_guard.sh, and
# pinned equal by tests/test_recover_stall_guard.py — this file deliberately
# does NOT source that library, because a long-running loop must not gain a new
# way to die at startup for a file it never needed before.
EXIT_RECOVER_REFUSED=7
# recover_stall.sh's other refusal: a process in its way belongs to ANOTHER
# checkout's run (the shared pid file names that checkout's driver, or two
# checkouts share one server root). Nothing was killed or restarted; retrying
# cannot help, so the cooldown stays armed. Kept in step with
# CAE_NOT_THIS_RUN_EXIT in scripts/run_session_lib.sh (pinned by
# tests/test_recover_stall_guard.py), for the same reason as above.
EXIT_RECOVER_NOT_THIS_RUN=8
# recover_stall.sh tore the run down but its `train.sh start` refused or failed:
# training is DOWN. Kept in step with EXIT_RESTART_FAILED in recover_stall.sh.
EXIT_RECOVER_RESTART_FAILED=9
# Last state we ALERTED on, so a persisting condition alerts ONCE per episode
# rather than once per poll. The 2026-08-08 outage wrote 27 identical STOPPED
# lines over 4h32m; a file that repeats itself every 10 minutes is a log, not
# an alert, and nobody read it. Transition-only makes each line mean "something
# changed" — which is the only thing worth waking someone for.
LAST_ALERT_F="${WATCHDOG_LAST_ALERT_F:-/tmp/chess_watchdog_last_alert}"
# The AUTO-RECOVER-SUPPRESSED escalation dedupes on its own key: it is a
# different piece of news from the STALLED verdict that produced it, but a
# persisting stall inside the cooldown must not re-say it every 10 minutes
# either. Both keys clear together when the state goes back to OK.
LAST_ESCALATE_F="${WATCHDOG_LAST_ESCALATE_F:-/tmp/chess_watchdog_last_escalate}"
# And the abandoned-pause branch dedupes on its own key too, for the same
# reason: a marker that cannot be removed is ONE piece of news, not one per
# poll. Keyed on outcome+path, so a different marker still alerts immediately.
LAST_CLEAR_F="${WATCHDOG_LAST_CLEAR_F:-/tmp/chess_watchdog_last_clear}"

stamp(){ date '+%m-%d %H:%M:%S'; }

# "watchdog: CRASHED pid=... rows=..." -> "CRASHED". Field 2 of the FIRST line:
# on an unhandled traceback $LINE is multi-line and a bare '{print $2}' would
# build a multi-line "state" that can never compare equal to anything.
# An empty state means the watchdog itself produced nothing (SIGKILL, interpreter
# death before main()). That is the MOST alarming case, so it must not fall
# through to the empty-string default and silently match the "" initial value of
# the dedupe key -- that would suppress this poll AND, since nothing gets
# written, every poll after it. Synthesize a state instead.
#
# Field 2 is only meaningful when the line IS the tool's contract. Trusting it
# unconditionally keys a traceback on "(most" (from "Traceback (most recent call
# last):"), so two DIFFERENT watchdog crashes collapse into one episode and the
# key left in /tmp tells an incident responder nothing.
state_of(){
    local s=""
    case "$1" in watchdog:*) s=$(printf '%s' "$1" | awk 'NR==1{print $2}') ;; esac
    [ -n "$s" ] || s="UNPARSEABLE-rc$2"
    printf '%s' "$s"
}

# Append to $ALERTF iff $2 (the dedupe key) differs from what $1 holds, and arm
# the key ONLY once the append has actually landed. Arming on a failed append
# (disk full on the repo partition, $ALERTF's directory gone -- $ALERTF and the
# key file are on DIFFERENT filesystems) would dedupe away an episode that was
# never delivered: an alert accepted and then silently dropped, which is the
# exact defect class this file exists to fix. Returns 0 iff a line was written.
# The ONLY writer to $ALERTF, so every alert in this file is checked and
# flattened by construction. ONE LINE PER ALERT is the file's whole contract --
# "every line here is news" -- and a traceback would otherwise land as N lines
# and read as N alerts. $LOGF keeps the unflattened text. Returns non-zero if
# the line did not land, so no caller can record "delivered" for an alert that
# was not.
alert_write(){
    local msg
    msg=$(printf '%s' "$1" | tr '\n' ' ')
    echo "$(stamp) $msg" >> "$ALERTF"
}

alert_once(){
    local keyf="$1" key="$2" msg="$3" last=""
    [ -f "$keyf" ] && last=$(cat "$keyf" 2>/dev/null || echo "")
    [ "$key" = "$last" ] && return 1
    alert_write "$msg" || return 1
    printf '%s' "$key" > "$keyf"
    return 0
}

# Notifier dispatch, kept at PARITY with train_watchdog.py's maybe_notify /
# _looks_like_shell: a multi-word command or pipeline goes through a shell, a
# bare executable path is exec'd directly. A path CONTAINING a space is
# unsupported by both paths -- it matches the metachar class and then word-splits
# in the shell. Moving notification out of --notify-cmd must not quietly narrow what
# WATCHDOG_NOTIFY_CMD accepts -- `notify-send training` is the form the tool's
# own docstring advertises, and "$cmd" "$msg" would look for an executable
# literally named "notify-send training" and fail into /dev/null.
notify(){
    case "$1" in
        *[\ \|\;\&\>\<\`\$]*) sh -c "$1 \"\$0\"" "$2" ;;
        *)                    "$1" "$2" ;;
    esac
}

ITER=0
while true; do
    ITER=$((ITER + 1))
    # --notify-cmd is deliberately NOT passed: notification is a TRANSITION
    # decision, and train_watchdog.py fires it on every non-OK check. One policy,
    # one place — the loop owns "is this worth telling someone about".
    LINE=$(PYTHONPATH=. python3 scripts/train_watchdog.py --state "$STATEF" 2>&1)
    RC=$?
    echo "$(stamp) $LINE" >> "$LOGF"

    STATE=$(state_of "$LINE" "$RC")
    # A silent watchdog still has to say something, or the alert line is a bare
    # timestamp and the reader learns nothing about why.
    MSG="$LINE"
    [ -n "$MSG" ] || MSG="watchdog: $STATE (the watchdog itself produced no output; rc=$RC)"

    if [ "$RC" -ne 0 ] && [ ! -f "$MARKER" ]; then
        if alert_once "$LAST_ALERT_F" "$STATE" "$MSG"; then
            # A NEW primary episode makes the escalation news again. Clearing it
            # only on the OK branch is not enough: STALLED -> CRASHED -> STALLED
            # never touches OK, so the second stall would re-alert but its
            # higher-severity "auto-recovery cannot fix this" line would be
            # deduped away against the first stall's key.
            rm -f "$LAST_ESCALATE_F"
            if [ -n "${WATCHDOG_NOTIFY_CMD:-}" ]; then
                # Fail-soft: a broken notifier must never kill the watchdog.
                notify "$WATCHDOG_NOTIFY_CMD" "$MSG" >/dev/null 2>&1 || true
            fi
        fi
    else
        # Back to OK (or a deliberate stop): re-arm so the NEXT episode alerts.
        # Clearing LAST_ESCALATE_F here is REDUNDANT and deliberately kept: every
        # route to a new escalation now passes through a new primary alert, which
        # clears it above, so no test can distinguish this line's presence (its
        # mutation survives, by design). It is the belt to that braces -- if the
        # primary path is ever restructured, the invariant "the escalate key never
        # outlives its primary episode" still holds at the OK boundary.
        rm -f "$LAST_ALERT_F" "$LAST_ESCALATE_F"
        if [ -f "$RECOVER_LAST_REFUSAL_F" ]; then
            rm -f "$RECOVER_LAST_REFUSAL_F" "$RECOVER_STAMP"
        fi
    fi

    # ── auto-recovery on confirmed STALLED (wedged-but-alive) ────────────
    if [ "$AUTO_RECOVER" = 1 ] && [ "$RC" = "$EXIT_STALLED" ] && [ ! -f "$MARKER" ]; then
        now=$(date +%s)
        # `had_stamp` is what makes the rollback below exact: with no prior
        # stamp the correct undo is to REMOVE the file, not to write back the
        # `last=0` sentinel, which would read as "recovered at the epoch".
        last=0; had_stamp=0
        [ -f "$RECOVER_STAMP" ] && { had_stamp=1; last=$(cat "$RECOVER_STAMP" 2>/dev/null || echo 0); }
        if [ $((now - last)) -lt "$RECOVER_COOLDOWN_S" ]; then
            # Deduped like any other alert: a stall that persists through the 2h
            # cooldown is ONE piece of news, not one per poll. Un-gated, this
            # branch alone reproduced the 27-identical-lines pattern the rest of
            # this file exists to kill.
            if [ -f "$RECOVER_LAST_REFUSAL_F" ]; then
                lrc=$(cat "$RECOVER_LAST_REFUSAL_F" 2>/dev/null)
                alert_once "$LAST_ESCALATE_F" "REFUSED-rc$lrc-$STATE" \
                    "AUTO-RECOVER STILL REFUSED (last attempt rc=$lrc; next attempt after the ${RECOVER_COOLDOWN_S}s cooldown) — NEEDS HUMAN: $MSG" || true
            else
                alert_once "$LAST_ESCALATE_F" "SUPPRESSED-$STATE" \
                    "AUTO-RECOVER SUPPRESSED (re-stall within cooldown ${RECOVER_COOLDOWN_S}s of last recovery) — NEEDS HUMAN: $MSG" || true
            fi
        else
            # NOT deduped: the cooldown stamp below already bounds this to once
            # per $RECOVER_COOLDOWN_S, so every FIRING line is by construction a
            # distinct event. It goes through alert_write only for the CHECKED
            # append -- the previous `tee -a … >> "$ALERTF"` could drop the alert
            # silently while the stamp below still armed, which is the same
            # accept-then-drop shape as the two blocking bugs above.
            echo "$(stamp) AUTO-RECOVER FIRING (STALLED, no marker): $LINE" >> "$LOGF"
            # A retry after a refusal is logged, not alerted: its outcome alert
            # below is the one piece of news, and it is deduped.
            if [ ! -f "$RECOVER_LAST_REFUSAL_F" ]; then
                alert_write "AUTO-RECOVER FIRING (STALLED, no marker): $MSG" \
                    || echo "$(stamp) WARN: FIRING alert could not be appended to $ALERTF" >> "$LOGF"
            fi
            echo "$now" > "$RECOVER_STAMP"
            # Run recovery to completion before the next poll (it restarts the stack).
            bash scripts/recover_stall.sh >> "$LOGF" 2>&1
            recover_rc=$?
            case "$recover_rc" in
                "$EXIT_RECOVER_NOT_THIS_RUN"|"$EXIT_RECOVER_RESTART_FAILED")
                    echo "$recover_rc" > "$RECOVER_LAST_REFUSAL_F" ;;
                # A successful recovery ends the episode: its escalation key
                # goes too, or a later refusal with the same key (rc=9, recover,
                # rc=9 with no poll in between) would be deduped as old news.
                # At the production cadence (2 h cooldown, 10 min polls) a poll
                # always intervenes; the state machine is right regardless.
                0)  rm -f "$RECOVER_LAST_REFUSAL_F" "$LAST_ESCALATE_F" ;;
                *)  rm -f "$RECOVER_LAST_REFUSAL_F" ;;
            esac
            # ⚑ A REFUSAL MUST NOT BURN THE COOLDOWN. The stamp is written
            # BEFORE the call on purpose — if this loop dies mid-recovery the
            # anti-flap bound must already be armed — but that made a refusal
            # cost a full $RECOVER_COOLDOWN_S of suppression for a recovery that
            # NEVER HAPPENED: the next two hours of genuine stalls would read
            # "SUPPRESSED (re-stall within cooldown of last recovery)" while no
            # last recovery existed. Roll the stamp back to exactly what it was.
            #
            # Reading $? does NOT change the loop's contract of surviving any
            # status recover_stall returns: nothing here exits, and this file
            # has no `set -e`.
            if [ "$recover_rc" = "$EXIT_RECOVER_REFUSED" ]; then
                if [ "$had_stamp" = 1 ]; then
                    echo "$last" > "$RECOVER_STAMP"
                else
                    rm -f "$RECOVER_STAMP"
                fi
                echo "$(stamp) recover_stall.sh REFUSED (rc=$recover_rc): an operator marker is present; cooldown stamp rolled back" >> "$LOGF"
                # Its own dedupe key: a marker that keeps refusing is ONE piece
                # of news, and it is DIFFERENT news from the STALLED verdict --
                # production is down, auto-recovery is structurally unable to
                # fix it, and only a human removing the marker will.
                alert_once "$LAST_ESCALATE_F" "REFUSED-$STATE" \
                    "AUTO-RECOVER REFUSED by recover_stall.sh (rc=$recover_rc, an operator stop/pause marker is present) — production stays DOWN until a human clears it: $MSG" || true
            elif [ "$recover_rc" = "$EXIT_RECOVER_NOT_THIS_RUN" ]; then
                echo "$(stamp) recover_stall.sh REFUSED (rc=$recover_rc): another checkout's run is in the way (see its REFUSING line above); nothing killed or restarted" >> "$LOGF"
                alert_once "$LAST_ESCALATE_F" "REFUSED-rc$recover_rc-$STATE" \
                    "AUTO-RECOVER REFUSED by recover_stall.sh (rc=$recover_rc, another checkout's run shares this run's pid file or server root) — NEEDS HUMAN: $MSG" || true
            elif [ "$recover_rc" = "$EXIT_RECOVER_RESTART_FAILED" ]; then
                echo "$(stamp) recover_stall.sh FAILED (rc=$recover_rc): the run was torn down but train.sh start refused or failed — training is DOWN (see recover_stall's FAILED line above)" >> "$LOGF"
                alert_once "$LAST_ESCALATE_F" "REFUSED-rc$recover_rc-$STATE" \
                    "AUTO-RECOVER FAILED by recover_stall.sh (rc=$recover_rc, train.sh start refused or failed after the teardown) — training is DOWN, NEEDS HUMAN: $MSG" || true
            fi
        fi
    fi

    # ── clear an ABANDONED pause marker (wrapper died holding it) ────────
    # No cooldown, and no alert_once: this removes one file and cannot restart
    # anything, so the anti-flap reasoning guarding recover_stall.sh does not
    # apply, and it is self-limiting -- once the marker is gone the trial
    # resumes, rows grow, and the verdict is OK. Every firing is therefore a
    # distinct event by construction, like the FIRING branch above.
    # `alert_write`, not `tee -a ... >> "$ALERTF"`: the append is CHECKED, which
    # is the property #371 added this helper for.
    if [ "$AUTO_RECOVER" = 1 ] && [ "$RC" = "$EXIT_PAUSE_ABANDONED" ] && [ ! -f "$MARKER" ]; then
        pm=$(printf '%s\n' "$LINE" | sed -n 's/.* pause_txt=\([^ ]*\).*/\1/p')
        # ⚑ RE-CHECK `pid=` HERE. The verdict already required a self-identifying
        # marker, but this is the line that DELETES, and it must not depend on a
        # sed of a human-readable status string having parsed the right path. An
        # operator's graceful_restart.py marker ("graceful restart in progress")
        # has no pid= and can never pass this.
        if [ -n "$pm" ] && [ -f "$pm" ] && grep -q 'pid=[0-9]' "$pm"; then
            held=$(tr '\n' ' ' < "$pm")
            # ⚑ BRANCH ON THE rm, AND DEDUPE. If the removal fails (read-only or
            # full filesystem, EPERM on a sticky dir) the old code still wrote
            # "CLEARED abandoned pause marker" -- a message asserting something
            # that did not happen -- and it wrote it EVERY POLL forever, because
            # this is the one branch that bypasses `alert_once`. That is #371's
            # 27-identical-lines behaviour reintroduced in the branch added by
            # the PR that cites #371. Reproduced: 4 identical lines on an
            # unwritable tune dir. Keyed on the marker path, so a genuinely new
            # abandoned window still alerts.
            if rm -f "$pm" 2>/dev/null && [ ! -e "$pm" ]; then
                # ⚑ N9: SAY WHAT WAS ACTUALLY CLEARED. `find_pause_txt` prefers
                # the root marker and we re-parse and remove that ONE path, but
                # `_resolve_pause_marker_paths` also honours per-trial
                # `train_trial_*/pause.txt`. With a second marker present the
                # trial stays parked while the alert said "CLEARING" --
                # fail-safe (the next verdict is PAUSED-HELD again) but the
                # alert overstated it, and an operator reading "cleared" and
                # seeing no resume looks in the wrong place. Count what is left
                # and name it.
                still=$(ls -1 "$(dirname "$pm")"/pause.txt \
                              "$(dirname "$pm")"/train_trial_*/pause.txt 2>/dev/null | wc -l)
                echo "$(stamp) CLEARED abandoned pause marker $pm — held: $held" >> "$LOGF"
                if [ "$still" -gt 0 ]; then
                    alert_once "$LAST_CLEAR_F" "cleared-partial:$pm" \
                        "CLEARED abandoned pause marker $pm (held: $held) but $still OTHER pause marker(s) REMAIN — the trial stays PARKED: $MSG" || true
                else
                    alert_once "$LAST_CLEAR_F" "cleared:$pm" \
                        "CLEARED ABANDONED PAUSE MARKER $pm — held: $held: $MSG" || true
                fi
            else
                # NOT cleared. Say that, once, rather than claiming success at
                # every poll for as long as the filesystem stays unwritable.
                echo "$(stamp) FAILED to remove abandoned pause marker $pm" >> "$LOGF"
                alert_once "$LAST_CLEAR_F" "rm-failed:$pm" \
                    "COULD NOT REMOVE abandoned pause marker $pm (held: $held) — production stays PARKED and this needs a human: $MSG" || true
            fi
        else
            alert_once "$LAST_CLEAR_F" "unclearable:$pm" \
                "PAUSE-ABANDONED but the marker was not clearable (parsed path='$pm') — NEEDS HUMAN: $MSG" || true
        fi
    fi

    if [ "$MAX_ITERS" -gt 0 ] && [ "$ITER" -ge "$MAX_ITERS" ]; then
        break
    fi
    sleep "$WATCHDOG_EVERY"
done
