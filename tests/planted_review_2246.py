"""This branch only: a reviewer's faults for pull request 2246. ``new``: the tests that it brings; ``rest``: what the same files held before. First without a fault."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDUCTOR, PREPARE, RECORD, INDEX = "scripts/rl_run_block.py", "docs/experiments/source/2026-12-28-job-stays/prepare.sh.txt", "docs/experiments/2026-12-28-rl-long-line-job-stays.md", "docs/experiments/README.md"
KEPT = "    finally:\n        if kept is not None:\n            kept.ends()\n"
SAYS = "    except Exception as exc:\n        says_failed(exc)\n        raise\n"
OLD = """last=$(find "$B" -maxdepth 1 -name 'run-[0-9]*' -printf '%f\\n' | sed 's/^run-//' | sort -n | tail -1); last=${last:-0}"""
LINE = next(x for x in (ROOT / PREPARE).read_text().splitlines() if x.startswith("last=$("))
STAYS = ["tests/test_run_stays.py", "-k", "leaves_the_last_log_of_its_job or in_its_jobs_turn"]
COPY = ["tests/test_job_stays_card_test.py", "-k", "numbered_after_the_runs"]
READ = ["tests/test_long_line_job_stays_record.py", "-k", "reading_of_the_first_blocks"]
FAULTS = [
    ("NO FAULT", CONDUCTOR, SAYS + KEPT, SAYS + KEPT, [*STAYS[:1], *COPY[:1], *READ[:1], "-k", " or ".join((STAYS[2], COPY[2], READ[2]))]),
    ("the final log is written to, stays", CONDUCTOR, "            writes_to(os.devnull)  # the log is final\n            says(code=code, goes_on=goes_on, why=kept.why)\n", "            says(code=code, goes_on=goes_on, why=kept.why)\n", STAYS),
    ("a failure passes for a good end, stays", CONDUCTOR, SAYS + KEPT, SAYS.replace("        raise\n", "") + KEPT, STAYS),
    ("the old line of prepare.sh", PREPARE, LINE, OLD, COPY),
    ("no run is seen at all", PREPARE, LINE, LINE.replace("-type d", "-type p"), COPY),
    ("files count too", PREPARE, LINE, LINE.replace(" -type d", ""), COPY),
    ("only one digit counts", PREPARE, LINE, LINE.replace("[0-9][0-9]*", "[0-9]"), COPY),
    ("sorted as words", PREPARE, LINE, LINE.replace("sort -n", "sort"), COPY),
    ("a folder that was kept counts as a run", PREPARE, LINE, LINE.replace("*\\)$/", "*\\).*$/"), COPY),
    ("the first run is taken, not the last", PREPARE, LINE, LINE.replace("tail -1", "head -1"), COPY),
    ("a median above the limit that is written below it", RECORD, "208.3, 179.7, 179.5", "207.3, 179.7, 179.5", READ),
    ("another ratio in the index", INDEX, "about 1.17 times as fast as LQ's last link", "about 1.23 times as fast as LQ's last link", READ),
]
for name, file, there, fault, _ in FAULTS:
    assert (ROOT / file).read_text().count(there) == 1, name
    assert (there == fault) == (name == "NO FAULT"), name
if sys.argv[1:] != ["plants"]:
    for name, file, there, fault, tests in FAULTS:
        path = ROOT / file
        text = path.read_text()
        path.write_text(text.replace(there, fault))
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-m", "", "-p", "no:cacheprovider", *tests], cwd=ROOT, capture_output=True, text=True, check=False, timeout=900)
        finally:
            path.write_text(text)
        said = " | ".join(x[:230] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR")) or "passed" in x or "%]" in x)
        print(f"FAULT {name}: {'SEEN' if r.returncode == 1 else f'NOT SEEN ({r.returncode})'} | {said}", flush=True)
