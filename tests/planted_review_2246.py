"""This branch only: a reviewer's wrong forms of the line in prepare.sh and of the numbers in the record, for 8a073592d. First without a fault."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREPARE, RECORD, INDEX = "docs/experiments/source/2026-12-28-job-stays/prepare.sh.txt", "docs/experiments/2026-12-28-rl-long-line-job-stays.md", "docs/experiments/README.md"
LINE = next(x for x in (ROOT / PREPARE).read_text().splitlines() if x.startswith("last=$("))
FIRST = """last=$(find "$B" -maxdepth 1 -name 'run-[0-9]*' -printf '%f\\n' | sed 's/^run-//' | sort -n | tail -1); last=${last:-0}"""
SECOND = """last=$(find "$B" -maxdepth 1 -type d -printf '%f\\n' | sed -n 's/^run-\\([0-9][0-9]*\\)$/\\1/p' | sort -n | tail -1); last=${last:-0}"""
COPY, READ = ["tests/test_job_stays_card_test.py", "-k", "number_that_no_run_had"], ["tests/test_long_line_job_stays_record.py", "-k", "reading_of_the_first_blocks"]
FAULTS = [
    ("NO FAULT", PREPARE, LINE, LINE, COPY),
    ("NO FAULT, the record", RECORD, "208.29", "208.29", READ),
    ("the first form: every name that begins so", PREPARE, LINE, FIRST, COPY),
    ("the form of 846bb6ac5: folders only", PREPARE, LINE, SECOND, COPY),
    ("a log alone does not count", PREPARE, LINE, LINE.replace("(\\.log)?", ""), COPY),
    ("a link does not count", PREPARE, LINE, LINE.replace("-maxdepth 1 ", "-maxdepth 1 ! -type l "), COPY),
    ("a folder does not count", PREPARE, LINE, LINE.replace("-maxdepth 1 ", "-maxdepth 1 ! -type d "), COPY),
    ("only logs count", PREPARE, LINE, LINE.replace("(\\.log)?", "(\\.log)"), COPY),
    ("only one digit counts", PREPARE, LINE, LINE.replace("[0-9]+", "[0-9]"), COPY),
    ("a folder with more in its name counts", PREPARE, LINE, LINE.replace("(\\.log)?$/", "(\\.log)?.*$/"), COPY),
    ("sorted as words", PREPARE, LINE, LINE.replace("sort -n", "sort"), COPY),
    ("the first run in place of the last", PREPARE, LINE, LINE.replace("tail -1", "head -1"), COPY),
    ("the same number again", PREPARE, "OUT=$B/run-$((last + 1))", "OUT=$B/run-$last", COPY),
    ("above by 0.4 s as before", RECORD, "above by 0.44 s", "above by 0.4 s", READ),
    ("the limit as before", RECORD, "at most 207.85 s", "at most 207.8 s", READ),
    ("another median of LQ", RECORD, "(225.72 and 231.08)", "(225.72 and 231.18)", READ),
    ("the first median below the limit", RECORD, "| 208.29, 179.74", "| 207.29, 179.74", READ),
    ("another ratio in the index", INDEX, "about 1.17 times as fast as LQ's last link", "about 1.23 times as fast as LQ's last link", READ),
]
FAULTS = [("NO FAULT, whole file", PREPARE, LINE, LINE, COPY[:1]), *[(f"{x[0]}, whole file", *x[1:4], COPY[:1]) for x in FAULTS if x[0] == "a folder does not count"]]
for name, file, there, fault, _ in FAULTS:
    n = (ROOT / file).read_text().count(there)
    assert n == 1 or name.startswith("NO FAULT") and n, (name, n)
    assert (there == fault) == name.startswith("NO FAULT"), name
if sys.argv[1:] != ["plants"]:
    for name, file, there, fault, tests in FAULTS:
        path = ROOT / file
        text = path.read_text()
        path.write_text(text.replace(there, fault))
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-m", "", "-p", "no:cacheprovider", *tests], cwd=ROOT, capture_output=True, text=True, check=False, timeout=900)
        finally:
            path.write_text(text)
        said = " | ".join(x[:200] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR", "E ")) or "%]" in x)
        print(f"FAULT {name}: {'SEEN' if r.returncode == 1 else f'NOT SEEN ({r.returncode})'} | {said}", flush=True)
