"""Global account cap for ``worker_self_register`` (issue #410).

Kept dependency-free so the yaml loader, the driver and the server can all
share ONE rule without the loader importing FastAPI.

⚑ THE CAP ALONE IS NOT THE FIX -- THE INEQUALITY IS. The retention sinks evict
largest-bucket-first under a fixed ENTRY ceiling, with one bucket per account
plus one for unattributed (legacy) entries. Once buckets outnumber the ceiling,
somebody must hold zero, and largest-first zeroes the legitimate heavy user
first (measured in #407: 5 minted accounts took a victim from 3 retained to 0).
With ``cap < ceiling`` the bucket count is at most ``cap + 1 <= ceiling``, so
under max-min eviction every bucket keeps at least one entry. A cap of 500
against today's 200-entry quarantine ceiling would look like a fix and change
nothing, so the inequality is enforced here, not documented.

What is counted: EVERY record in the users db, admin-created and disabled
accounts included, because every one of them is a retention bucket. Self-
registration is refused once that count reaches the cap; the admin CLI is not
capped, so an operator who adds accounts past the cap is making that choice
deliberately.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# `create_app`'s retention entry ceilings. Not yaml-configurable today, which
# is why the loader can check the inequality against these constants; the
# server re-checks against the values it was actually constructed with.
DEFAULT_QUARANTINE_MAX_ENTRIES = 200
DEFAULT_ARENA_MAX_ENTRIES = 5000

DEFAULT_ENTRY_CEILINGS: Mapping[str, int] = {
    "quarantine_max_entries": DEFAULT_QUARANTINE_MAX_ENTRIES,
    "arena_max_entries": DEFAULT_ARENA_MAX_ENTRIES,
}

CAP_KEY = "worker_self_register_max_accounts"


def validate_self_register_cap(
    *,
    enabled: bool,
    cap: Any,
    entry_ceilings: Mapping[str, int] = DEFAULT_ENTRY_CEILINGS,
    source: str,
) -> int | None:
    """Return the realized cap (``None`` = unset), or raise ``ValueError``.

    * self-registration ON with no cap is refused: there is no "unlimited".
    * a cap must be a real integer >= 1 (``bool`` and numeric strings are
      refused -- ``true`` or ``"50"`` here is a typo, not a number).
    * a cap must be strictly below every ENABLED (> 0) entry ceiling.

    A cap with the flag off is still validated, so a bad value cannot sit
    unnoticed until the day the flag is flipped.
    """
    if cap is None:
        if enabled:
            raise ValueError(
                f"{source}: worker_self_register is on but {CAP_KEY} is not set. "
                "Self-registration needs a global account cap (issue #410); set "
                f"{CAP_KEY} to an integer below every retention entry ceiling "
                f"({_describe(entry_ceilings)})."
            )
        return None
    if isinstance(cap, bool) or not isinstance(cap, int):
        raise ValueError(
            f"{source}: {CAP_KEY} must be an integer, got "
            f"{type(cap).__name__} {cap!r}."
        )
    if cap < 1:
        raise ValueError(f"{source}: {CAP_KEY} must be >= 1, got {cap}.")
    for name, ceiling in entry_ceilings.items():
        if int(ceiling) > 0 and cap >= int(ceiling):
            raise ValueError(
                f"{source}: {CAP_KEY}={cap} must be < {name}={int(ceiling)}. With "
                "at least as many accounts as retention entries, largest-bucket-"
                "first eviction can take a legitimate user's retained entries to "
                "zero (issue #410)."
            )
    return cap


def _describe(entry_ceilings: Mapping[str, int]) -> str:
    return ", ".join(f"{k}={int(v)}" for k, v in entry_ceilings.items())
