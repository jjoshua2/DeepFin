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

The defaults are the values registered for LM (docs/experiments/2026-12-24-rl-long-line-compiled-forward.md). Reads two files; no card, no torch.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PAYS, DOES_NOT_PAY, NOT_READ = 0, 3, 4
QUIET_MS, LEAST, GAIN = 140.0, 20, 1.10


def generations(log: Path) -> dict[int, tuple[float, float]]:
    """generation -> (seconds of the whole job, milliseconds of training an update). A resume writes the same line again."""
    out = {}
    with log.open() as f:
        for text in f:
            if text.startswith("health {"):
                h = json.loads(text[len("health "):])
                out[int(h["generation"])] = (h["ns"] / 1e9, 1000 * h["train_wall_s"] / h["updates"])
    return out


def quiet(line: dict[int, tuple[float, float]], limit_ms: float) -> list[int]:
    return [g for g in sorted(line) if all(k in line and line[k][1] <= limit_ms for k in (g - 1, g, g + 1))]


def said(name: str, line: dict[int, tuple[float, float]], calm: list[int]) -> str:
    def median(of: list[int]) -> str:
        return f"{statistics.median(line[g][0] for g in of):.1f} s" if of else "-"

    busy = [g for g in line if g not in calm]
    return (f"{name}: {len(line)} generations{f', {min(line)} to {max(line)}' if line else ''}; quiet {len(calm)}, median {median(calm)}; "
            f"the others {len(busy)}, median {median(busy)}")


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
    before, after = generations(a.before), generations(a.after)
    reached = a.last in after
    after = {g: x for g, x in after.items() if g <= a.last}
    calm = [quiet(x, a.quiet_ms) for x in (before, after)]
    print(said("before", before, calm[0]))
    print(said("after ", after, calm[1]))
    why = [] if reached else [f"generation {a.last} is not in the log yet"]
    why += [f"{len(c)} quiet generations {side}, {a.least} are needed" for side, c in zip(("before", "after"), calm, strict=True) if len(c) < a.least]
    if why:
        print(f"NOT READ: {'; '.join(why)}. This is no pass")
        return NOT_READ
    old, new = (statistics.median(x[g][0] for g in c) for x, c in zip((before, after), calm, strict=True))
    limit = old / a.gain
    word = "PAYS" if new <= limit else "DOES NOT PAY"
    print(f"{word}: {new:.1f} s against {old:.1f} s in quiet hours, {old / new:.3f} times as fast; the limit is {limit:.1f} s ({a.gain:g} times)")
    return PAYS if new <= limit else DOES_NOT_PAY


if __name__ == "__main__":
    sys.exit(main())
