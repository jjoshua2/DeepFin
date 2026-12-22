"""Every table of a run (scripts/runs) is read by the code, and its record in docs/experiments holds all of its values. A file of its
own, because a change of the documents alone runs only the tests that read the records (scripts/validate.py)."""

from __future__ import annotations

from scripts import run_table


def test_every_table_of_the_repository_is_read_and_stands_in_its_record():
    for path in sorted((run_table.ROOT / "scripts/runs").glob("*.py")):
        if path.stem != "__init__":
            table = run_table.load(path.stem.upper())
            run_table.Table(table)
            run_table.check_record(table)
