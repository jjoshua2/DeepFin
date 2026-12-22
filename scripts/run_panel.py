"""The Stockfish panel after the end seal of a run that is described by a table: every arm against the control at equal elapsed job time.

VP's panel (scripts/vp_panel.py, whose text explains the readings and the words) with the table's lines, openings, rungs and order
of the arms. The name of ``--run`` chooses the table. The rule for the next main line, as the table gives it:

  - An arm that ``qualifies`` with a "clear gain" needs a CLEAR GAIN at 256 simulations. An arm that qualifies on its "point" may
    also have NO CLEAR GAIN and a point above 0. An arm with HARM at 100 simulations, or one that ended early, never qualifies.
  - A CLEAR GAIN goes before a better point. Among several of the same kind the table's ``order`` decides.
  - With no such arm the control stays. ``owner_decides`` names the arms that need a CLEAR GAIN and are ahead without one, or have
    one beside another arm's that leads.

    python scripts/run_panel.py {times|pilot|argv|seal|decide|check} --run R --bank B --out O --end-sha256 E ..  (as vp_panel.py)
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_checks, vn_panel, vp_panel
from scripts.run_checks import Checks
from scripts.run_table import DEPTHS


class Panel:
    """The names that VP's panel reads and that its command asks for, over one table."""

    DECIDES, SEARCH = vp_panel.DECIDES, vp_panel.SEARCH  # the player's search is the loop's Q scale, which no table changes
    # A cell may be played beside a foreign GPU job while the owner allows it: its score is a count of games at fixed simulations
    # and nodes, which a slower card does not change.
    SHARES_GPU = True
    times = staticmethod(vp_panel.times)

    def __init__(self, checks: Checks) -> None:
        t = checks.t
        self.__doc__ = __doc__  # the command's help
        self.CHECKS, self.CONTROL, self.PARENT_LINE = checks, t.control, t.parent_line
        self.LADDER = {s: list(t.ladder) for s in DEPTHS}
        self.START_RUNG = dict(t.start_rungs)
        self.EVENT = f"scratch-{t.name.lower()}"
        self.CONTRASTS = [(x, t.control) for x in t.arms]
        self.BOOK, self.PILOT_CHUNKS, self.ORDER = t.book, tuple(t.pilot_chunks), tuple(t.order)
        self.MIN_SEALED = {x: t.lines[x].min_sealed for x in t.arms}
        self.ON_POINT = tuple(x for x in t.arms if not t.lines[x].needs_clear_gain)
        self._start, self._inputs, self._audit, self._cell = map(self._over, ("_start", "_inputs", "_audit", "_cell"))
        self.argv, self.find, self.plan, self.pilot_rows = map(self._over, ("argv", "find", "plan", "pilot_rows"))
        self.pilot, self.decision, self.decide = map(self._over, ("pilot", "decision", "decide"))

    def _over(self, name: str) -> Any:
        """VP's function over this table."""
        return functools.partial(getattr(vp_panel, name), this=self)

    @staticmethod
    def also_reported(_arms: dict[str, dict]) -> dict:
        return {}


def main() -> int:
    if "--run" not in sys.argv[:-1]:
        raise SystemExit("--run is needed: its name chooses the table")
    return vn_panel.command(Panel(run_checks.of_run(Path(sys.argv[sys.argv.index("--run") + 1]))))


if __name__ == "__main__":
    sys.exit(main())
