"""Does a long line make its generations faster than the line before it? Quiet hours of the one against quiet hours of the other.

    python scripts/line_pace.py --before LL/line.log --after LM/line.log --last 735

Both files are the logs that a line's supervisor writes: one ``health {json}`` line a generation. The time compared is ``ns``, the whole job.

**What quiet means.** Other work on the machine slows a generation by more than the change that is to be judged. The training of the net is the same
in both lines, so its milliseconds an update show that work. A generation counts as quiet when its own training and that of the generations right
before and after it took at most ``--quiet-ms`` an update. One generation alone may train fast in a busy hour. A generation without a neighbour
in its log is not counted.

**The words,** with their exit codes. The limit is the median of the quiet generations before, divided by ``--gain``.

  PAYS (0)           the median of the quiet generations after is at or below the limit
  DOES NOT PAY (3)   it is above
  NOT READ (4)       the log does not reach ``--last`` yet, or one side has fewer than ``--least`` quiet generations. This is no pass.

**One way out when too few generations after are quiet.** Other work can only make a generation slower. So when the median of ALL of them is at
or below the limit, quiet or not, the word is PAYS. When it is above, the busy hours may be the cause, and the word stays NOT READ.

A generation whose time the supervisor could not know (``"ns": null``: it sealed a finished job whose start it had lost) stands in no median.
Its training was timed, so its neighbours are judged as ever.

The defaults are the values registered for LM (docs/experiments/2026-12-24-rl-long-line-compiled-forward.md). Reads two files; no card, no torch.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

PAYS, DOES_NOT_PAY, NOT_READ = 0, 3, 4
QUIET_MS, LEAST, GAIN = 140.0, 20, 1.10


class Line(NamedTuple):
    """What the log says of each generation."""

    seconds: dict[int, float]  # of the whole job; a generation is missing here when the supervisor did not know
    train_ms: dict[int, float]  # an update


def generations(log: Path, last: int | None = None) -> Line:
    """The generations up to ``last``. A resume writes the same line again."""
    line = Line({}, {})
    with log.open() as f:
        for text in f:
            if text.startswith("health {"):
                h = json.loads(text[len("health "):])
                g = int(h["generation"])
                if last is not None and g > last:
                    continue
                line.train_ms[g] = 1000 * h["train_wall_s"] / h["updates"]
                if h["ns"] is not None:
                    line.seconds[g] = h["ns"] / 1e9
    return line


def quiet(line: Line, limit_ms: float) -> list[int]:
    return [g for g in sorted(line.seconds) if all(line.train_ms.get(k, math.inf) <= limit_ms for k in (g - 1, g, g + 1))]


def median(line: Line, of: list[int]) -> float:
    return statistics.median(line.seconds[g] for g in of) if of else math.nan


def said(name: str, line: Line, calm: list[int]) -> str:
    known, there = sorted(line.seconds), line.train_ms
    return (f"{name}: {len(there)} generations{f', {min(there)} to {max(there)}' if there else ''}; quiet {len(calm)}, median {median(line, calm):.1f} s; "
            f"all whose time is known {len(known)}, median {median(line, known):.1f} s")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--before", type=Path, required=True, help="the log of the line that is the yardstick")
    p.add_argument("--after", type=Path, required=True, help="the log of the line that is judged")
    p.add_argument("--last", type=int, required=True, help="the judged line's generation at which this is read; later ones are left out")
    p.add_argument("--quiet-ms", type=float, default=QUIET_MS)
    p.add_argument("--least", type=int, default=LEAST, help="quiet generations needed on either side")
    p.add_argument("--gain", type=float, default=GAIN, help="so many times as fast is the least that pays")
    a = p.parse_args(argv)
    if a.least < 1 or not a.gain >= 1 or not a.quiet_ms > 0:
        p.error("--least and --gain are at least 1, --quiet-ms is above 0")
    before, after = generations(a.before), generations(a.after, a.last)
    calm, judged = quiet(before, a.quiet_ms), quiet(after, a.quiet_ms)
    print(said("before", before, calm))
    print(said("after ", after, judged))
    old, over = median(before, calm), "in quiet hours"
    limit = old / a.gain
    why = [] if a.last in after.train_ms else [f"generation {a.last} is not in the log yet"]
    if len(calm) < a.least:
        why.append(f"{len(calm)} quiet generations before, {a.least} are needed")
    if len(judged) < a.least:
        few, judged, over = len(judged), sorted(after.seconds), "over all hours"
        if len(judged) < a.least or not median(after, judged) <= limit:
            why.append(f"{few} quiet generations after, {a.least} are needed, and the median of all is not at or below the limit")
    if why:
        print(f"NOT READ: {'; '.join(why)}. This is no pass")
        return NOT_READ
    new = median(after, judged)
    word = "PAYS" if new <= limit else "DOES NOT PAY"
    print(f"{word}: {new:.1f} s {over} against {old:.1f} s in quiet hours, {old / new:.3f} times as fast; the limit is {limit:.1f} s ({a.gain:g} times)")
    return PAYS if new <= limit else DOES_NOT_PAY


if __name__ == "__main__":
    sys.exit(main())
