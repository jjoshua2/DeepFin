"""A rest of the card between two generations: for so many seconds after the last work of one nobody gives it work for the next.

In the long line the learn step after such a rest was rarely a slow one (docs/experiments/2027-01-01-rl-long-line-card-rest.md). A table asks for it with ``block.rest_s``
(scripts/run_block.py).

* **It begins with the last work:** the last record of the generation's players, or the end of the learn step beside them if that came later.
* **It ends for the players first.** Those that stay are given the next generation when it is over.
* **The trainer begins then too, or later.** Its build is work for the card: the net and the optimizer go there, and the held-out rows are read before the first update. So it waits
  before its build, and has read its rows by then, which needs no card. With ``block.trainer_later_s`` it waits so much longer, from the moment when the players have been given the next
  generation. Where nobody was given one, it counts from the rest that was asked for.
* **It changes no bit.** Nobody computes anything else for it.

What the record of the learn step says under ``card_rest`` is measured when the trainer goes on, and not taken from what was asked. All times are ``time.time``, as in the players' own records:
the audit compares them with those (scripts/run_checks.py).
"""
from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any


def _until(at: float, most: float) -> float:
    """Waits for that time, and returns for how long. A clock that is set back by less than ``most`` costs as many seconds. One that is set back further ends the wait after twice
    ``most``, and the audit will refuse the generation."""
    begun = time.monotonic()
    while (more := min(at - time.time(), begun + 2 * most - time.monotonic())) > 0:
        time.sleep(more)
    return time.monotonic() - begun


class CardRest:
    """Of one process. One that makes several learn steps gives them the same one. Before each of them somebody calls ``waits``, and the learn step calls the others."""

    def __init__(self, seconds: float, trainer_later: float = 0) -> None:
        self.seconds, self.later = float(seconds), float(trainer_later)
        self._last: float | None = None  # the last work before this rest
        self._told: float | None = None  # when players were given the next generation after it; None: nobody was
        self._waited = 0.0
        self._said: dict[str, Any] | None = None

    def waits(self, last_work: float, begin: Callable[[], bool]) -> None:
        """Returns when the trainer may go to the card. ``last_work``: when somebody last gave it work. ``begin`` is called when it has rested: it gives those players the next generation
        who begin then, and says whether there were any."""
        self._last, self._told, self._said = last_work, None, None
        over = last_work + self.seconds
        self._waited = _until(over, self.seconds)
        if begin():
            self._told = over = time.time()
        if self.later:
            self._waited += _until(over + self.later, self.later)

    def ends(self) -> None:
        """The trainer gives the card its first work now."""
        if self._last is None:
            raise RuntimeError("the card was to rest before this learn step, and nobody waited for that")
        began = time.time()
        after = began - self._last
        self._said = {"asked_s": self.seconds, "trainer_later_s": self.later, "last_work": self._last, "players_told": self._told, "trainer_began": began, "trainer_after_s": round(after, 3),
                      "waited_s": round(self._waited, 3)}
        self._last = None  # of this learn step alone
        print(f"[simple_rl] the trainer goes to the card {after:.1f} s after the last work there, {self.seconds + self.later:g} s were asked for. It waited {self._waited:.1f} s of them, and did "
              "other work in the rest", file=sys.stderr, flush=True)

    def says(self) -> dict[str, Any]:
        """For the record of the learn step, when it has done its last work on the card."""
        if self._said is None:
            raise RuntimeError("the card was to rest before this learn step, and did not")
        return {**self._said, "trainer_left": time.time()}
