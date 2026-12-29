"""This branch only: a reviewer's faults against the three new tests of pull request 2247. A fault in the data file comes with a new hash in the record, so that the hash does not give it away."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/experiments"
RECORD, DATA, OLD = D / "2026-12-27-rl-long-line-whole-set.md", D / "2026-12-27-rl-long-line-whole-set/reading-a-1455.json", D / "2026-12-24-rl-long-line-newer-pin/reading-a-975.json"
INDEX, LL, LO, LP = D / "README.md", D / "2026-12-23-rl-scratch-long-line.md", D / "2026-12-24-rl-long-line-newer-pin.md", D / "2026-12-24-rl-long-line-after-2175.md"
NEW = "follows_from_its_cells or gain_since_the_fork or older_records_name"


def text(path, there, fault):
    def plant():
        t = path.read_text()
        assert t.count(there) == 1, (path.name, there, t.count(there))
        path.write_text(t.replace(there, fault))
    return plant


def data(change, rehash=True):
    def plant():
        was = hashlib.sha256(DATA.read_bytes()).hexdigest()
        d = json.loads(DATA.read_text())
        change(d)
        DATA.write_text(json.dumps(d, indent=1))
        if rehash:
            text(RECORD, was, hashlib.sha256(DATA.read_bytes()).hexdigest())()
    return plant


def cell(name, by):
    def change(d):
        c = d["cells"][name]["wins_draws_losses"]
        d["cells"][name]["wins_draws_losses"] = [x + y for x, y in zip(c, by)]
        assert sum(d["cells"][name]["wins_draws_losses"]) == 200
    return change


def put(*keys, value):
    def change(d):
        for k in keys[:-1]:
            d = d[k]
        assert d[keys[-1]] != value
        d[keys[-1]] = value
    return change


def older_cell():
    d = json.loads(OLD.read_text())
    name = next(k for k in d["cells"] if k.startswith("n2048_A-973_s256"))
    w, r, x = d["cells"][name]["wins_draws_losses"]
    d["cells"][name]["wins_draws_losses"] = [w + 1, r, x - 1]
    OLD.write_text(json.dumps(d, indent=1))


C, G = "calculated_by_the_author", "gain_by_block_1452_minus_972_and_so_on"
FAULTS = [
    ("NO FAULT", lambda: None),
    ("NO FAULT, the data file written anew with its hash", data(lambda d: None)),
    ("one win more in a cell at 256", data(cell("n2048_A-1453_s256_c10", (1, 0, -1)))),
    ("one win more in a cell at 100", data(cell("n768_A-1455_s100_c14", (1, 0, -1)))),
    ("two draws for a win and a loss, the same score", data(cell("n2048_A-1452_s256_c0", (1, -2, 1)))),
    ("a changed cell, the hash as it was", data(cell("n2048_A-1452_s256_c0", (1, -2, 1)), rehash=False)),
    ("one win more in a cell of the older four", older_cell),
    ("the hash of a cell's games", data(put("cells", "n2048_A-1452_s256_c0", "games_sha256", value="0" * 64))),
    ("a wrong gain in the decision, 256", data(put("decision", "at", "256", "point", value=68.32772630302401))),
    ("a wrong gain in the decision's own point", data(put("decision", "point", value=68.32772630302401))),
    ("a wrong bound in the decision, 256", data(put("decision", "at", "256", "bound", value=10.44521309943957))),
    ("a wrong gain since the fork", data(put("decision", "against_the_fork", "point", value=205.63856522746147))),
    ("a wrong block in the data", data(put(C, G, "256", value=[84.1, 72.0, 56.7, 57.6]))),
    ("two blocks changed places in the text", text(RECORD, "+84.1, +72.0, +56.7 and +56.6", "+72.0, +84.1, +56.7 and +56.6")),
    ("a wrong block in the text, 100", text(RECORD, "+87.5, +60.6, +56.8 and +95.0", "+87.5, +60.6, +56.8 and +96.0")),
    ("a wrong gain in the table", text(RECORD, "| 0.600 | 0.504 | **+67.3 [46.9, 87.8]** |", "| 0.600 | 0.504 | **+68.3 [46.9, 87.8]** |")),
    ("a wrong limit in the table", text(RECORD, "| +30, passed |", "| +40, passed |")),
    ("a wrong gain in the first line of the section", text(RECORD, "**+67.3 Elo [46.9, 87.8] at 256 searches, where +30 was needed: the line goes on (2026-12-28).**", "**+77.3 Elo [46.9, 87.8] at 256 searches, where +30 was needed: the line goes on (2026-12-28).**")),
    ("a wrong gain in the head of the record", text(RECORD, "let the line go on:** +67.3 Elo [46.9, 87.8] at 256 searches, across", "let the line go on:** +77.3 Elo [46.9, 87.8] at 256 searches, across")),
    ("a wrong gain since the fork at 100 in both", lambda: (data(put(C, "against_the_fork_at_100", "point", value=189.0))(), text(RECORD, "+188.0 [166.4, 209.7]", "+189.0 [166.4, 209.7]")())),
    ("a wrong interval since the fork at 100 in the text", text(RECORD, "+188.0 [166.4, 209.7]", "+188.0 [176.4, 199.7]")),
    ("a wrong slope", text(RECORD, "That is 181 Elo ± 20", "That is 191 Elo ± 20")),
    ("a wrong slope of the last stretch", text(RECORD, "gives 168 ± 51", "gives 168 ± 21")),
    ("a wrong ratio", text(RECORD, "0.52 times as much", "0.62 times as much")),
    ("a wrong first gain beside the ratio", text(RECORD, "The first 480 generations gave +128.3, the second 480 gave +67.3", "The first 480 generations gave +118.3, the second 480 gave +67.3")),
    ("the range at 256", text(RECORD, "That is 0.52 times as much [0.33, 0.77]", "That is 0.52 times as much [0.43, 0.67]")),
    ("the reviewer's range in the author's place", text(RECORD, "That is 0.52 times as much [0.33, 0.77]", "That is 0.52 times as much [0.34, 0.76]")),
    ("the ratio at 100", text(RECORD, "it is 0.66 times [0.43, 0.98]", "it is 0.56 times [0.43, 0.98]")),
    ("the range at 100", text(RECORD, "it is 0.66 times [0.43, 0.98]", "it is 0.66 times [0.43, 0.88]")),
    ("the logarithm's ratio", text(RECORD, "By the logarithm it would be 0.59 times", "By the logarithm it would be 0.69 times")),
    ("inside becomes outside", text(RECORD, "That lies inside both ranges", "That lies outside both ranges")),
    ("the second gain beside the ratio", text(RECORD, "the second 480 gave +67.3** at 256 searches", "the second 480 gave +76.3** at 256 searches")),
    ("the conclusion turned round", text(RECORD, "so the reading neither confirms nor contradicts the logarithm", "so the reading confirms the logarithm")),
    ("the reviewer's range in the last part", text(RECORD, "[0.34, 0.76] at 256 searches and [0.42, 0.98] at 100", "[0.44, 0.76] at 256 searches and [0.42, 0.98] at 100")),
    ("the interval in the first line of the section", text(RECORD, "**+67.3 Elo [46.9, 87.8] at 256 searches, where +30 was needed: the line goes on (2026-12-28).**", "**+67.3 Elo [56.9, 77.8] at 256 searches, where +30 was needed: the line goes on (2026-12-28).**")),
    ("a wrong bound of the older reading", lambda: OLD.write_text(OLD.read_text().replace('"bound": 20.881187156229', '"bound": 10.881187156229', 1))),
    ("a wrong SE of the author's at 100", data(put(C, "against_the_fork_at_100", "se", value=5.51))),
    ("a wrong forecast", text(RECORD, "The logarithm gave +64 [50, 77]", "The logarithm gave +54 [50, 77]")),
    ("how much more the next opponent needs", text(RECORD, "and 45 Elo more are enough", "and 95 Elo more are enough")),
    ("a wrong gain in the index", text(INDEX, "(2026-12-27-rl-long-line-whole-set.md#the-reading-at-a-1455): +67.3 Elo", "(2026-12-27-rl-long-line-whole-set.md#the-reading-at-a-1455): +76.3 Elo")),
    ("a wrong gain since the fork in the index", text(INDEX, "the line has gained 195.6 [174.5, 216.8]", "the line has gained 295.6 [174.5, 216.8]")),
    ("a wrong gain in LL's note", text(LL, "the line goes on.** +67.3 Elo", "the line goes on.** +76.3 Elo")),
    ("a wrong gain since the fork in LL's note", text(LL, "Since the fork it is +195.6 [174.5, 216.8]", "Since the fork it is +295.6 [174.5, 216.8]")),
    ("LP's note points nowhere", text(LP, "[the reading at A-1455](2026-12-27-rl-long-line-whole-set.md#the-reading-at-a-1455) let the line go on", "[the reading at A-1455](2026-12-27-rl-long-line-whole-set.md#the-start) let the line go on")),
]
FILES = (RECORD, DATA, OLD, INDEX, LL, LO, LP)
was = {p: p.read_bytes() for p in FILES}
for name, plant in FAULTS:
    try:
        plant()
        assert name.startswith("NO FAULT") or any(p.read_bytes() != b for p, b in was.items()), name
        if sys.argv[1:] == ["plants"]:
            continue
        out = []
        for which in (["-k", NEW],):  # the three new tests, then every test that opens these records
            tests = ["tests/test_long_line_whole_set_record.py"] if which else sorted({str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_*record*.py")})
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider", *tests, *which], cwd=ROOT, capture_output=True, text=True, check=False, timeout=900)
            out.append((r.returncode, [x.split("::")[-1][:150] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))]))
        say = lambda c: "SEEN" if c == 1 else f"NOT SEEN ({c})"
        print(f"FAULT {name}: new tests {say(out[0][0])} | {out[0][1]}", flush=True)
    finally:
        for p, b in was.items():
            p.write_bytes(b)
print("all plants find their places")
