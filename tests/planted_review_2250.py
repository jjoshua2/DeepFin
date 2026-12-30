"""A reviewer's look at pull request 2250: slips in the evidence file, each with its new sha written into the record, so that the hash cannot be what sees it; and slips in the texts."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests import test_long_line_whole_set_record as t  # noqa: E402

DOCS = ROOT / "docs/experiments"
DATA, RECORD = DOCS / "2026-12-28-rl-long-line-job-stays/reading-a-2175.json", DOCS / "2026-12-28-rl-long-line-job-stays.md"
INDEX, LL, PLAN, LV, LW = (DOCS / x for x in ("README.md", "2026-12-23-rl-scratch-long-line.md", "2026-12-24-rl-long-line-after-2175.md", "2026-12-29-rl-long-line-goes-on.md",
                                               "2026-12-29-rl-long-line-bridge.md"))
OLD = [DOCS / "2026-12-27-rl-long-line-whole-set/reading-a-1455.json", DOCS / "2026-12-24-rl-long-line-newer-pin/reading-a-975.json"]
FILES = (DATA, RECORD, INDEX, LL, PLAN, LV, LW, *OLD)
NEW = [getattr(t, x) for x in ("test_the_closing_reading_at_2175_follows_from_its_cells", "test_the_stretches_up_to_2175_and_their_differences_follow_from_the_evidence",
                               "test_the_index_and_the_other_records_name_the_reading_at_2175")]
was = {p: p.read_bytes() for p in FILES}


def seen() -> list[str]:
    out = []
    for f in NEW:
        try:
            f()
        except Exception as exc:  # noqa: BLE001
            out.append(f"{f.__name__[5:32]}: {type(exc).__name__}")
    return out


def data(change, path: Path = DATA):
    def plant() -> None:
        old = hashlib.sha256(path.read_bytes()).hexdigest()
        d = json.loads(path.read_text())
        change(d)
        path.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        RECORD.write_text(RECORD.read_text().replace(old, hashlib.sha256(path.read_bytes()).hexdigest()))
    return plant


def text(path: Path, old: str, new: str):
    def plant() -> None:
        x = path.read_text()
        assert x.count(old) >= 1, (path.name, old)
        path.write_text(x.replace(old, new, 1))
    return plant


def put(*at, value):
    def change(d) -> None:
        for k in at[:-1]:
            d = d[k]
        assert d[at[-1]] != value
        d[at[-1]] = value
    return change


def flips(name):
    def change(d) -> None:
        x = d["cells"][name]["wins_draws_losses"]
        x[0], x[2] = x[0] + 1, x[2] - 1
    return change


M = "calculated_by_the_author"
FAULTS = [("NO FAULT, only another layout of the evidence file", data(lambda d: None))]
FAULTS += [(f"one game more won in {c}", data(flips(c))) for c in json.loads(was[DATA])["cells"]]
FAULTS += [
    ("the point", data(put("decision", "point", value=52.07311449937414))),
    ("the bound at 256, in the evidence alone", data(put("decision", "at", "256", "bound", value=19.467485865793005))),
    ("a score", data(put("decision", "at", "256", "scores", "new", value=0.6686))),
    ("the older four", data(put("decision", "nets", "old", value=[1451, 1452, 1453, 1454]))),
    ("a missing cell", data(put("decision", "missing", value=["x"]))),
    ("a block at 256", data(put(M, "gain_by_block_2172_minus_1452_and_so_on", "256", value=[39.4, 56.0, 37.3, 71.7]))),
    ("the gain at 768 nodes", data(put(M, "gain_at_100_against_768_nodes_which_does_not_count", "point", value=54.4))),
    ("the range at 768 nodes", data(put(M, "gain_at_100_against_768_nodes_which_does_not_count", "interval", value=[33.0, 73.8]))),
    ("since the fork", data(put(M, "against_the_fork_at_256", "point", value=247.7))),
    ("the SE since the fork", data(put(M, "against_the_fork_at_256", "se", value=7.21))),
    ("a difference", data(put(M, "elo_an_e_fold_minus_that_of_the_stretch_before_at_256", "point", value=-31.04))),
    ("a difference's range that leaves out 0", data(put(M, "elo_an_e_fold_minus_that_from_495_to_1455_at_256", "interval", value=[-100.4, -7.9]))),
    ("a drawn range", data(put(M, "elo_an_e_fold_minus_that_from_495_to_1455_at_256", "drawn", value=[-109.1, -8.8]))),
    ("a cell of the fork's nets", data(flips("n2048_A-492_s256_c0"), OLD[1])),
    ("the gain in the record's table", text(RECORD, "**+51.1 [30.6, 71.5]** | +30, passed |", "**+52.1 [30.6, 71.5]** | +30, passed |")),
    ("the range in the record's first line", text(RECORD, "gave +51.1 Elo [30.6, 71.5]", "gave +51.1 Elo [36.0, 66.1]")),
    ("the slope of the last stretch", text(RECORD, "| 127 ± 51 |", "| 137 ± 51 |")),
    ("e-folds", text(RECORD, "| 1.48 |", "| 1.38 |")),
    ("the first two together", text(RECORD, "(181 ± 20)", "(191 ± 20)")),
    ("a difference in the text", text(RECORD, "−54 [−117, +9]", "−54 [−117, −9]")),
    ("a drawn range in the text", text(RECORD, "[−119, +9]", "[−109, +9]")),
    ("the score that called for the second opponent", text(RECORD, "had scored 0.759", "had scored 0.749")),
    ("a gain in the index", text(INDEX, "+51.1 Elo [30.6, 71.5]", "+61.1 Elo [30.6, 71.5]")),
    ("the gain in LL's note", text(LL, "+51.1 Elo [30.6, 71.5]", "+15.1 Elo [30.6, 71.5]")),
    ("the gain in the plan", text(PLAN, "+51.1 Elo [30.6, 71.5]", "+51.1 Elo [30.6, 75.1]")),
    ("the gain in LV's record", text(LV, "+51.1 Elo [30.6, 71.5]", "+51.1 Elo [30.6, 72.5]")),
    ("the gain in LW's record", text(LW, "+51.1 Elo [30.6, 71.5]", "+15.1 Elo [30.6, 71.5]")),
    ("UNTIED? the time of the reading", text(RECORD, "2 hours and 15 minutes, from 03:46", "3 hours and 15 minutes, from 03:46")),
    ("UNTIED? the lost time", text(RECORD, "sealed 406 s after", "sealed 460 s after")),
    ("UNTIED? the forecast", text(RECORD, "| +61 ± 14 |", "| +51 ± 14 |")),
    ("UNTIED? half of the growth", text(RECORD, "| grows half as fast (the plan) | +32 |", "| grows half as fast (the plan) | +52 |")),
]
print("as it is:", seen() or "all three pass", flush=True)
cells = []
for name, plant in FAULTS:
    try:
        plant()
        got = seen()
        if name.startswith("one game more"):
            cells.append((name, bool(got)))
        else:
            print(f"{'SEEN' if got else 'NOT SEEN'}: {name} | {got}", flush=True)
    finally:
        for p, b in was.items():
            p.write_bytes(b)
print("cells with one game more won:", len(cells), "seen:", sum(x for _, x in cells), "not seen:", [n for n, x in cells if not x])
