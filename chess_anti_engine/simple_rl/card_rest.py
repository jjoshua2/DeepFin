"""A rest of the card between two generations: for so many seconds after the last work of one nobody gives it work for the next.

In the long line the learn step after such a rest is rarely a slow one (docs/experiments/2027-01-01-rl-long-line-card-rest.md). A table asks for it with ``block.rest_s``
(scripts/run_block.py).

* **It begins with the last work:** the last record of the generation's players, or the end of the learn step beside them if that came later.
* **It ends for the trainer and the players alike.** The trainer's build is work for the card: the net and the optimizer go there, and the held-out rows are read before the first
  update. So the trainer waits before its build, and has read its rows by then, which needs no card. Players that stay are given the next generation no earlier.
* **It changes no bit.** Nobody computes anything else for it, or in another order.

What the record of the learn step says under ``card_rest`` is measured when the trainer goes on, and not taken from what was asked. All times are ``time.time``, as in the players' own records:
the audit compares them with those (scripts/run_checks.py).
"""
from __future__ import annotations

import sys
import time
from typing import Any


class CardRest:
    """Of one process. One that makes several learn steps gives them the same one. Before each of them somebody calls ``waits``, and the learn step calls the others."""

    def __init__(self, seconds: float) -> None:
        self.seconds = float(seconds)
        self._last: float | None = None  # the last work before this rest
        self._waited = 0.0
        self._said: dict[str, Any] | None = None

    def waits(self, last_work: float) -> None:
        """Returns when the card has rested. ``last_work``: when somebody last gave it work."""
        self._last, self._said = last_work, None
        begun = time.monotonic()
        # A clock that is set back by less than the rest costs as many seconds. One that is set back further ends the wait here, and the audit will refuse the generation.
        while (more := min(last_work + self.seconds - time.time(), begun + 2 * self.seconds - time.monotonic())) > 0:
            time.sleep(more)
        self._waited = time.monotonic() - begun

    def ends(self) -> None:
        """The trainer gives the card its first work now."""
        if self._last is None:
            raise RuntimeError("the card was to rest before this learn step, and nobody waited for that")
        began = time.time()
        self._said = {"asked_s": self.seconds, "last_work": self._last, "trainer_began": began, "rested_s": round(began - self._last, 3), "waited_s": round(self._waited, 3)}
        self._last = None  # of this learn step alone
        print(f"[simple_rl] the card has rested for {began - self._said['last_work']:.1f} s, {self.seconds:g} s were asked for. The trainer waited {self._waited:.1f} s of them, and did other work before",
              file=sys.stderr, flush=True)

    def says(self) -> dict[str, Any]:
        """For the record of the learn step, when it has done its last work on the card."""
        if self._said is None:
            raise RuntimeError("the card was to rest before this learn step, and did not")
        return {**self._said, "trainer_left": time.time()}
