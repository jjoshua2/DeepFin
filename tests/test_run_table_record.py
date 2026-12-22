"""The record of a run with a table (scripts/run_table.py): it holds every value of the table, once and alone, and so does the record of
each table in scripts/runs. A file of its own that walks no run, because a change of the documents alone runs only the tests that
read the records (scripts/validate.py)."""

from __future__ import annotations

import pytest

from scripts import run_table

RECORD = "docs/experiments/2026-12-31-example.md"
TABLE = {"name": "WB", "record": RECORD, "lines": {"C": {"generations": 48, "change": {}}}, "disk": {"floor_gib": 40, "claim_min_gib": 120}}
FLOOR = "| `disk.floor_gib` | `40` |\n"


def _check(tmp_path, text: str, table: dict | None = None) -> None:
    path = tmp_path / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    run_table.check_record(table or TABLE, tmp_path)


def test_every_table_of_the_repository_is_read_and_stands_in_its_record():
    for path in sorted((run_table.ROOT / "scripts/runs").glob("*.py")):
        if path.stem != "__init__":
            table = run_table.load(path.stem.upper())
            run_table.Table(table)
            run_table.check_record(table)


def test_the_record_must_hold_every_value(tmp_path):
    with pytest.raises(ValueError, match="has no record"):
        run_table.check_record(TABLE, tmp_path)
    block = run_table.block(TABLE)
    assert FLOOR in block
    for text in (f"# A run\n\n{block}\nMore words.\n", block, f"\n{block}", f"# A run\n \n{block.rstrip()}"):
        _check(tmp_path, text)
    text = f"# A run\n\n{block}\nMore words.\n"
    for other in ({**TABLE, "name": "WZ"}, {**TABLE, "lines": {"C": {"generations": 47, "change": {}}}}, {**TABLE, "more": 1},
                  {k: x for k, x in TABLE.items() if k != "disk"}):
        with pytest.raises(ValueError, match="does not hold the table's values, once and alone"):
            _check(tmp_path, text, other)


@pytest.mark.parametrize("text", [
    "# A run\n\n{block}| `disk.floor_gib` | `100` |\n\nMore.\n",  # another value of a key, below the block
    "# A run\n\n{block}`disk.floor_gib` | 100\n\nMore.\n",  # a row needs no bar in front
    "# A run\n\n{block}Words that belong to the table.\n",
    "# A run\n\n| `disk.floor_gib` | `100` |\n{block}\nMore.\n",  # above its header
    "# A run\n\n{block}\nMore.\n\n{block}",  # two of them
    "# A run\n\n{block}\nMore.\n\n|value|registered|\n|---|---|\n| `disk.floor_gib` | `100` |\n",
    "# A run\n\nNo block.\n"])
def test_a_record_with_another_row_or_block_is_refused(tmp_path, text):
    with pytest.raises(ValueError, match="does not hold the table's values, once and alone"):
        _check(tmp_path, text.replace("{block}", run_table.block(TABLE)))
