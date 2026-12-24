"""scripts/verify_evidence_stamps.py on a fabricated log and a temp bank.

Every verdict is asserted by EXIT CODE (the gate's contract), with the printed
line checked only to pin which citation produced it.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import re
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "verify_evidence_stamps.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_evidence_stamps", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # @dataclass resolves annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


VES = _load()

_PREFIX_TABLE = """| Prefix | Expands to |
|---|---|
| `B/` | `~/chess-artifacts/ops/bank one` |
| `~/chess-artifacts/` | `~/chess-artifacts` |
| `~/` | `~/` |
"""


def _sha8(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


_ZONE = "America/New_York"
_HEADER = f"# Log. Stamp time zone: `{_ZONE}`\n\n"


def _mtime_stamp(path: Path, zone: str = _ZONE) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, ZoneInfo(zone)).strftime("%m-%d %H:%M")


@pytest.fixture
def bank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    root = tmp_path / "artifacts"
    one = root / "ops" / "bank one"  # a path with a space
    (one / "arenas" / "m1").mkdir(parents=True)
    (one / "arenas" / "m1" / "pool.json").write_text('{"elo": 1}\n')
    (one / "arenas" / "m1" / "results.jsonl").write_text('{"games": 2}\n')
    for pin in ("aaa", "bbb"):
        (one / f"guard_{pin}_rep0.json").write_text("zero\n")
        (one / f"guard_{pin}_rep1.json").write_text("one\n")
    living = one / "living.log"
    living.write_text("line\n")
    os.utime(living, (1_700_000_000, 1_700_000_000))
    home = tmp_path / "home"
    (home / "engines").mkdir(parents=True)
    (home / "engines" / "notes.txt").write_text("notes\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CHESS_ARTIFACTS_ROOT", raising=False)
    return {"root": root, "one": one, "home": home, "tmp": tmp_path}


def _run(bank: dict[str, Path], body: str, allow: str | None = None,
         root_flag: bool = True) -> tuple[int, str, Path]:
    log = bank["tmp"] / "log.md"
    log.write_text(_HEADER + _PREFIX_TABLE + "\n" + body)
    if allow is not None:
        (bank["tmp"] / "log.stamp-allowlist.txt").write_text(allow)
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        argv = [str(log), "--prefix-source", str(log)]
        if root_flag:
            argv += ["--artifacts-root", str(bank["root"])]
        rc = VES.main(argv)
    return rc, buf.getvalue(), log


def _status(out: str, status: str) -> list[str]:
    return [ln for ln in out.splitlines() if ln.startswith(status + " ")]


def _ok_row(bank: dict[str, Path]) -> str:
    pool = bank["one"] / "arenas" / "m1" / "pool.json"
    res = bank["one"] / "arenas" / "m1" / "results.jsonl"
    # A row citing two files: a prefixed path, then a bare name resolved beside it.
    return f"| m1 | `B/arenas/m1/pool.json` [`{_sha8(pool)}`], `results.jsonl` [`{_sha8(res)}`] |\n"


def test_ok_sha_mtime_two_files_and_home(bank: dict[str, Path]) -> None:
    living = bank["one"] / "living.log"
    notes = bank["home"] / "engines" / "notes.txt"
    body = (_ok_row(bank)
            + f"| l | `B/living.log` [mtime {_mtime_stamp(living)}] |\n"
            + f"| h | `~/engines/notes.txt` [`{_sha8(notes)}`] |\n")
    rc, out, _ = _run(bank, body)
    assert rc == 0, out
    assert sum(ln.startswith("OK ") for ln in out.splitlines()) == 4, out
    assert "results.jsonl" in out
    assert not any(ln.startswith(("DRIFT", "MISSING")) for ln in out.splitlines()), out


def test_sha_drift_fails(bank: dict[str, Path]) -> None:
    rc, out, _ = _run(bank, "| m1 | `B/arenas/m1/pool.json` [`deadbeef`] |\n")
    assert rc == 1, out
    drift = [ln for ln in out.splitlines() if ln.startswith("DRIFT")]
    assert len(drift) == 1, out
    assert "log.md:9 B/arenas/m1/pool.json" in drift[0], out


def test_drift_in_second_file_of_a_row_fails(bank: dict[str, Path]) -> None:
    pool = bank["one"] / "arenas" / "m1" / "pool.json"
    body = f"| m1 | `B/arenas/m1/pool.json` [`{_sha8(pool)}`], `results.jsonl` [`0badc0de`] |\n"
    rc, out, _ = _run(bank, body)
    assert rc == 1, out
    drift = [ln for ln in out.splitlines() if ln.startswith("DRIFT")]
    assert len(drift) == 1, out
    assert "results.jsonl" in drift[0], out


def test_mtime_drift_fails(bank: dict[str, Path]) -> None:
    rc, out, _ = _run(bank, "| l | `B/living.log` [mtime 01-01 00:00] |\n")
    assert rc == 1, out
    assert len(_status(out, "DRIFT")) == 1, out


def test_new_missing_fails_and_allow_listed_passes(bank: dict[str, Path]) -> None:
    body = _ok_row(bank) + "| x | `B/arenas/gone.json` [`12345678`] |\n"
    rc, out, _ = _run(bank, body)
    assert rc == 1, out
    assert "gone.json" in "".join(_status(out, "MISSING")), out
    rc, out, _ = _run(bank, body, allow="B/arenas/gone.json | deleted, superseded by m1\n")
    assert rc == 0, out
    assert "allow-listed" in out
    # Allow-listing one token does not excuse a second, new MISSING citation.
    rc, out, _ = _run(bank, body + "| y | `B/other.json` |\n", allow="B/arenas/gone.json | deleted\n")
    assert rc == 1, out
    assert [ln for ln in _status(out, "MISSING") if "other.json" in ln], out


def test_allow_list_line_without_reason_is_a_usage_error(bank: dict[str, Path]) -> None:
    rc, _, _ = _run(bank, _ok_row(bank), allow="B/arenas/gone.json\n")
    assert rc == 2


def test_glob_and_brace_per_option_stamps(bank: dict[str, Path]) -> None:
    s0 = _sha8(bank["one"] / "guard_aaa_rep0.json")
    s1 = _sha8(bank["one"] / "guard_aaa_rep1.json")
    rc, out, _ = _run(bank, f"| g | `B/guard_*_rep{{0,1}}.json` [`{s0}`] / [`{s1}`] |\n")
    assert rc == 0, out
    # One file of a byte-equality glob changes: the stamp no longer holds for every match.
    (bank["one"] / "guard_bbb_rep1.json").write_text("changed\n")
    rc, out, _ = _run(bank, f"| g | `B/guard_*_rep{{0,1}}.json` [`{s0}`] / [`{s1}`] |\n")
    assert rc == 1, out
    assert _status(out, "DRIFT"), out
    (bank["one"] / "guard_bbb_rep1.json").write_text("one\n")
    # One stamp must hold for EVERY match: rep0 and rep1 differ, so this is DRIFT.
    rc, out, _ = _run(bank, f"| g | `B/guard_*_rep{{0,1}}.json` [`{s0}`] |\n")
    assert rc == 1, out
    assert _status(out, "DRIFT"), out
    rc, out, _ = _run(bank, f"| g | `B/guard_*_rep0.json` [`{s0}`] |\n")
    assert rc == 0, out
    # A stamp count that fits neither the options (2) nor the matches (4) is DRIFT, not a silent OK.
    rc, out, _ = _run(bank, f"| g | `B/guard_*_rep{{0,1}}.json` [`{s0}`] / [`{s1}`] / [`{s1}`] |\n")
    assert rc == 1, out
    assert _status(out, "DRIFT"), out


def test_prefix_map_is_read_from_the_table(bank: dict[str, Path]) -> None:
    other = bank["root"] / "elsewhere" / "arenas" / "m1"
    other.mkdir(parents=True)
    (other / "pool.json").write_text("different\n")
    log = bank["tmp"] / "log.md"
    table = _PREFIX_TABLE.replace("ops/bank one", "elsewhere")
    pool = bank["one"] / "arenas" / "m1" / "pool.json"
    log.write_text(_HEADER + table + f"\n| m1 | `B/arenas/m1/pool.json` [`{_sha8(pool)}`] |\n")
    rc = VES.main([str(log), "--prefix-source", str(log), "--artifacts-root", str(bank["root"])])
    assert rc == 1  # resolved under `elsewhere/`, whose pool.json has another sha


def test_unstamped_bare_names_are_not_citations(bank: dict[str, Path]) -> None:
    rc, out, _ = _run(bank, _ok_row(bank) + "Edit `chess_anti_engine/foo.py` and `children.npz`.\n")
    assert rc == 0, out


def test_real_log_prefix_table_parses() -> None:
    prefixes = VES.read_prefix_map(VES.DEFAULT_LOG, Path("/artifacts"))
    assert {"RC/", "R/", "F/", "WK/", "~/"} <= set(prefixes)
    assert prefixes["RC/"] == "/artifacts/operations/rl-claude-20261119"
    assert VES.read_declared_tz(VES.DEFAULT_LOG) == "America/New_York"


@pytest.mark.parametrize(
    "stamp",
    [
        "[`{h4}`]",  # too short
        "[`{H}`]",  # upper-case hex
        "[{h}]",  # no backticks
        "[mtime 11-21 9:30]",  # malformed mtime
        ": [`{h}`]",  # separated from the token by a colon
    ],
    ids=["short", "uppercase", "no-backticks", "bad-mtime", "after-colon"],
)
def test_malformed_stamps_fail(bank: dict[str, Path], stamp: str) -> None:
    pool = bank["one"] / "arenas" / "m1" / "pool.json"
    h = _sha8(pool)
    text = stamp.format(h=h, h4=h[:4], H=h.upper())
    for token in ("B/arenas/m1/pool.json", "results.jsonl"):  # prefixed and bare
        rc, out, _ = _run(bank, _ok_row(bank) + f"| x | `{token}`{'' if text.startswith(':') else ' '}{text} |\n")
        assert rc == 1, out
        assert _status(out, "MALFORMED"), out


def test_minimum_sha_length_is_eight(bank: dict[str, Path]) -> None:
    pool = bank["one"] / "arenas" / "m1" / "pool.json"
    h = hashlib.sha256(pool.read_bytes()).hexdigest()
    assert VES.MIN_SHA == 8
    rc, out, _ = _run(bank, f"| x | `B/arenas/m1/pool.json` [`{h[:8]}`] |\n")
    assert rc == 0, out
    rc, out, _ = _run(bank, f"| x | `B/arenas/m1/pool.json` [`{h[:7]}`] |\n")
    assert rc == 1, out
    assert _status(out, "MALFORMED"), out
    rc, out, _ = _run(bank, f"| x | `B/arenas/m1/pool.json` [`{h}`] |\n")  # the full digest is fine
    assert rc == 0, out


@pytest.mark.parametrize("token", ["b/arenas/m1/pool.json", "B /arenas/m1/pool.json"])
def test_near_miss_prefix_is_malformed(bank: dict[str, Path], token: str) -> None:
    rc, out, _ = _run(bank, f"| x | `{token}` |\n")
    assert rc == 1, out
    assert _status(out, "MALFORMED"), out


def test_mtime_uses_the_declared_zone_not_the_machine_tz(
        bank: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    living = bank["one"] / "living.log"
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        rc, out, _ = _run(bank, f"| l | `B/living.log` [mtime {_mtime_stamp(living)}] |\n")
        assert rc == 0, out
        rc, out, _ = _run(bank, f"| l | `B/living.log` [mtime {_mtime_stamp(living, 'UTC')}] |\n")
        assert rc == 1, out
    finally:
        monkeypatch.undo()
        time.tzset()


def test_chess_artifacts_root_env(bank: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHESS_ARTIFACTS_ROOT", str(bank["root"]))
    rc, out, _ = _run(bank, _ok_row(bank), root_flag=False)
    assert rc == 0, out
    monkeypatch.setenv("CHESS_ARTIFACTS_ROOT", str(bank["tmp"] / "nowhere"))
    rc, out, _ = _run(bank, _ok_row(bank), root_flag=False)
    assert rc == 1, out
    assert _status(out, "MISSING"), out


def test_prefix_mentions_in_prose_are_not_citations(bank: dict[str, Path]) -> None:
    body = "`~/chess-artifacts` is the root; `.../` is the previous directory; `B/` is a prefix.\n" + _ok_row(bank)
    rc, out, _ = _run(bank, body)
    assert rc == 0, out
    assert sum(ln.startswith("OK ") for ln in out.splitlines()) == 2, out


def test_stamp_wrapped_onto_the_next_line_still_counts(bank: dict[str, Path]) -> None:
    rc, out, _ = _run(bank, "See `B/arenas/m1/pool.json`\n  [`deadbeef`].\n")
    assert rc == 1, out
    assert _status(out, "DRIFT"), out


@pytest.mark.parametrize(
    "prose",
    [
        "fixed in [0c795fb7a] by the reviewer.",  # commit in brackets
        "see [a0bc34416](https://example.invalid/commit/a0bc34416).",  # markdown commit link
        "merged as [`7fea1b889`].",  # backticked commit after a prose word
        "the [mtime column] is local.",  # prose mtime
        "the run [deadbeef] and [cafe1234 rows].",  # hex words
        "see `docs/README.md` [a0bc34416](https://example.invalid/commit/a0bc34416).",  # link after a path
        "the `F/arenas/` [mtime column] is listed.",  # prose mtime after a path
        "the `v2` [cafe1234 rows] table.",  # hex word after a token that is not path-like
        "see `docs/README.md`, fixed later in [0c795fb7a].",  # bracket later on the line, not after the token
        "see `docs/README.md`, merged as [`7fea1b889`].",  # strong shape later on the line
    ],
)
def test_prose_brackets_are_silent(bank: dict[str, Path], prose: str) -> None:
    rc, out, _ = _run(bank, prose + "\n")
    assert rc == 0, out
    assert not _status(out, "MALFORMED"), out


def test_letters_only_hex_after_a_token_is_malformed(bank: dict[str, Path]) -> None:
    rc, out, _ = _run(bank, _ok_row(bank) + "| x | `B/arenas/m1/pool.json` [deadbeef] |\n")
    assert rc == 1, out
    assert _status(out, "MALFORMED"), out


@pytest.mark.parametrize(
    "line",
    ["`scripts/arena_x.py` [`a0bc34416`] carries the fix.",
     "see `chess_anti_engine/x.py`\n[`a0bc34416`] for the code."],
    ids=["plain", "wrapped"],
)
def test_stamped_repo_path_not_in_the_bank_reads_missing(bank: dict[str, Path], line: str) -> None:
    # A commit is cited as code `a0bc34416`; a bracketed stamp after a path is a bank
    # citation, and one the bank lacks must be loud, not skipped.
    rc, out, _ = _run(bank, _ok_row(bank) + line + "\n")
    assert rc == 1, out
    assert _status(out, "MISSING"), out


@pytest.mark.parametrize(
    "stamp",
    ["[`dead`]", "[DEADBEEF]", "[`{H}`]", ": [`{h}`]", "[mtime 11-21 9:30]"],
    ids=["short", "upper-bare", "upper-backticked", "after-colon", "bad-mtime"],
)
def test_malformed_after_an_extensionless_token(bank: dict[str, Path], stamp: str) -> None:
    sums = bank["one"] / "SHA256SUMS"
    sums.write_text("sums\n")
    h = _sha8(sums)
    text = stamp.format(h=h, H=h.upper())
    sep = "" if text.startswith(":") else " "
    rc, out, _ = _run(bank, f"| s | `B/SHA256SUMS` [`{h}`] |\n| x | `SHA256SUMS`{sep}{text} |\n")
    assert rc == 1, out
    assert _status(out, "MALFORMED"), out


# ---- files that left the bank for the external drive -----------------------

_TAR = "Drive-Archive-1/bank_one__bulk.tar"
_GONE = "bank one/old/run"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _line(name: str, text: str, time_: str = "2026-11-20 02:22", tar: str = _TAR) -> str:
    return f"B/old/run/{name} | {tar} | {_GONE}/{name} | {_sha(text)} | {time_}\n"


def _archive(bank: dict[str, Path], *lines: str) -> None:
    (bank["tmp"] / "log.stamp-archive.txt").write_text("# comment\n\n" + "".join(lines))


def test_archived_file_passes_and_names_tar_and_member(bank: dict[str, Path]) -> None:
    body = f"| x | `B/old/run/a.json` [`{_sha('a')[:8]}`], `sub/b.txt` [`{_sha('b')[:8]}`], `B/old/run/a.json` |\n"
    rc, out, _ = _run(bank, body)
    assert rc == 1, out
    assert len(_status(out, "MISSING")) == 3, out
    _archive(bank, _line("a.json", "a"), _line("sub/b.txt", "b"))
    rc, out, _ = _run(bank, body)
    assert rc == 0, out
    found = _status(out, "ARCHIVED")
    assert len(found) == 3, out  # the bare name resolves beside the archived file before it
    assert all(_TAR in ln for ln in found), out
    assert f"{_GONE}/sub/b.txt" in found[1], out
    assert "ARCHIVED 3, DRIFT 0, MISSING 0" in out


def test_lost_file_still_fails_beside_an_archived_one(bank: dict[str, Path]) -> None:
    _archive(bank, _line("a.json", "a"))
    rc, out, _ = _run(bank, "| x | `B/old/run/a.json`, `B/old/run/lost.json` |\n")
    assert rc == 1, out
    assert len(_status(out, "ARCHIVED")) == 1, out
    missing = _status(out, "MISSING")
    assert len(missing) == 1, out
    assert "lost.json" in missing[0], out


@pytest.mark.parametrize("stamp", ["[`deadbeef`]", "[mtime 11-20 02:23]"])
def test_archived_file_with_another_stamp_is_drift(bank: dict[str, Path], stamp: str) -> None:
    _archive(bank, _line("a.json", "a"))
    rc, out, _ = _run(bank, f"| x | `B/old/run/a.json` {stamp} |\n")
    assert rc == 1, out
    assert len(_status(out, "DRIFT")) == 1, out


def test_archived_glob_and_brace(bank: dict[str, Path]) -> None:
    _archive(bank, _line("a.stats", "a", "2026-11-20 02:10"), _line("b.stats", "b"), _line("deep/c.stats", "c", "2026-11-20 09:00"))
    body = "| x | `B/old/run/*.stats` [mtime 11-20 02:22] |\n"
    rc, out, _ = _run(bank, body)
    assert rc == 0, out
    assert "c.stats" not in _status(out, "ARCHIVED")[0], out  # `*` stays inside one folder
    rc, out, _ = _run(bank, "| x | `B/old/run/*.stats` [mtime 11-20 09:00] |\n")
    assert rc == 1, out
    # One option on disk, one archived, each with its own stamp.
    here = bank["one"] / "guard_aaa_rep0.json"
    both = "| x | `B/{guard_aaa_rep0.json,old/run/a.stats}` [`%s` / `%s`] |\n"
    rc, out, _ = _run(bank, both % (_sha8(here), _sha("a")[:8]))
    assert rc == 0, out
    rc, out, _ = _run(bank, both % (_sha("a")[:8], _sha8(here)))
    assert rc == 1, out


def test_brace_with_one_lost_option_is_missing(bank: dict[str, Path]) -> None:
    _archive(bank, _line("a.json", "a"))
    for body in ("| x | `B/{guard_aaa_rep0.json,old/run/a.json,old/run/lost.json}` |\n",
                 "| x | `B/old/run/{a,lost}.json` |\n"):
        rc, out, _ = _run(bank, body)
        assert rc == 1, out
        assert len(_status(out, "MISSING")) == 1, out


def test_archived_star_does_not_reach_into_a_folder(bank: dict[str, Path]) -> None:
    _archive(bank, _line("a.json", "a"), _line("deep/b.json", "b"))
    rc, out, _ = _run(bank, f"| x | `B/old/run/*` [`{_sha('a')[:8]}`] |\n")
    assert rc == 0, out  # one stamp for every match: deep/b.json would not hold it


def test_each_record_is_checked_with_its_own_list(bank: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    body = "| x | `B/old/run/a.json` |\n"
    _archive(bank, _line("a.json", "a"))
    rc, _, log = _run(bank, body)
    assert rc == 0
    other = bank["tmp"] / "other.md"
    other.write_text(log.read_text())
    flags = ["--prefix-source", str(log), "--artifacts-root", str(bank["root"])]
    assert VES.main([str(log), str(other), *flags]) == 1
    missing = _status(capsys.readouterr().out, "MISSING")
    assert len(missing) == 1
    assert "other.md:" in missing[0]


@pytest.mark.parametrize("stamp", ["[`deadbeef`]", "[mtime 11-20 02:22]"])
def test_dangling_link_under_a_stamp_is_drift(bank: dict[str, Path], stamp: str) -> None:
    (bank["one"] / "gone.link").symlink_to(bank["one"] / "nowhere")
    rc, out, _ = _run(bank, f"| x | `B/*.link` {stamp} |\n")
    assert rc == 1, out
    assert "dangling" in _status(out, "DRIFT")[0], out


def test_glob_with_one_file_kept_and_one_archived(bank: dict[str, Path]) -> None:
    kept = bank["one"] / "old" / "run" / "a.stats"
    kept.parent.mkdir(parents=True)
    kept.write_text("same")
    body = f"| x | `B/old/run/*.stats` [`{_sha('same')[:8]}`] |\n"
    _archive(bank, _line("b.stats", "same"))
    rc, out, _ = _run(bank, body)
    assert rc == 0, out
    assert not _status(out, "STALE-ARCHIVE"), out
    _archive(bank, _line("b.stats", "other"))  # one stamp for both: the archived one must hold it too
    rc, out, _ = _run(bank, body)
    assert rc == 1, out


def test_a_file_on_disk_is_checked_on_disk(bank: dict[str, Path]) -> None:
    kept = bank["one"] / "old" / "run" / "a.json"
    kept.parent.mkdir(parents=True)
    kept.write_text("changed")
    _archive(bank, _line("a.json", "a"))
    rc, out, _ = _run(bank, f"| x | `B/old/run/a.json` [`{_sha('a')[:8]}`] |\n")
    assert rc == 1, out  # the archive's hash does not excuse a changed file
    assert len(_status(out, "DRIFT")) == 1, out
    assert len(_status(out, "STALE-ARCHIVE")) == 1, out


@pytest.mark.parametrize("line", [
    f"B/old/a.json | {_TAR} | old/a.json | {'a' * 16} | 2026-11-20 02:22\n",  # not a full sha256
    f"B/old/a.json | {_TAR} | old/a.json | {'a' * 64}\n",  # no time
    f"B/old/a.json | {_TAR} | old/a.json | {'a' * 64} | 11-20 02:22\n",  # no year
    f"B/old/a.json | {_TAR} |  | {'a' * 64} | 2026-11-20 02:22\n",  # no member
    f"B/old/a.json | {_TAR} | old/a.json | {'a' * 64} | 2026-11-20 02:22 | 0x200\n",  # no position
    f"B/old/a.json | {_TAR} | old/a.json | {'a' * 64} | 2026-11-20 02:22 | 512 | x\n",
    f"B/old/a.json | Drive-Archive-1 | old/a.json | {'a' * 64} | 2026-11-20 02:22\n",  # a folder, no tar
    f"old/a.json | {_TAR} | old/a.json | {'a' * 64} | 2026-11-20 02:22\n",  # no bank prefix
    f"B/old/a.json | {_TAR} | old/b.json | {'a' * 64} | 2026-11-20 02:22\n",  # another file's member
    f"B/old/a.json | {_TAR} | new/a.json | {'a' * 64} | 2026-11-20 02:22\n",  # same name, another folder
    f"B/old/a.json | {_TAR} | d/a.json | {'a' * 64} | 2026-11-20 02:22\n",  # only a part of a folder's name
    _line("a.json", "a") + _line("a.json", "b"),  # one file in two states
])
def test_archive_line_not_in_form_is_a_usage_error(bank: dict[str, Path], line: str) -> None:
    _archive(bank, line)
    rc, _, _ = _run(bank, _ok_row(bank))
    assert rc == 2


def _on_the_drive(bank: dict[str, Path], *files: tuple[str, str, str]) -> tuple[Path, dict[str, int]]:
    """A tar with these files (name, text, time), as the external drive has it, and the position of each."""
    path = bank["tmp"] / "drive" / _TAR
    path.parent.mkdir(parents=True, exist_ok=True)
    at: dict[str, int] = {}
    with tarfile.open(path, "w") as tar:
        for name, text, time_ in files:
            info = tarfile.TarInfo(f"{_GONE}/{name}")
            info.size, info.mtime = len(text), int(datetime.fromisoformat(f"{time_}:17").replace(tzinfo=ZoneInfo("America/New_York")).timestamp())
            at[name] = tar.offset
            tar.addfile(info, io.BytesIO(text.encode()))
    return path, at


def _against_the_drive(bank: dict[str, Path], body: str) -> int:
    rc, out, log = _run(bank, body)
    assert rc == 0, out         # a plain run takes the list's word
    return VES.main([str(log), "--prefix-source", str(log), "--artifacts-root", str(bank["root"]), "--archive-root", str(bank["tmp"] / "drive")])


FILES = (("z.json", "z", "2026-11-20 02:22"), (f"{'long/' * 30}a.json", "a" * 700, "2026-11-20 02:22"), ("b.json", "b", "2026-07-01 23:59"))


@pytest.mark.parametrize("with_position", [True, False])
@pytest.mark.parametrize(("name", "text", "time_", "want"), [
    *((*file, 0) for file in FILES),
    (FILES[1][0], "a", "2026-11-20 02:22", 1),          # another content
    ("b.json", "b", "2026-07-01 23:58", 1),             # another time
    ("b.json", "b", "2026-07-02 03:59", 1),             # the time in another zone
    ("c.json", "b", "2026-07-01 23:59", 1),             # no such file
])
def test_archive_root_reads_each_listed_file_in_its_tar(bank: dict[str, Path], capsys: pytest.CaptureFixture[str], with_position: bool,
                                                        name: str, text: str, time_: str, want: int) -> None:
    _, at = _on_the_drive(bank, *FILES)
    good = _line("z.json", "z")
    _archive(bank, good, *([] if name == "z.json" else [
        _line(name, text, time_).rstrip("\n") + (f" | {at.get(name, at['b.json'])}\n" if with_position else "\n")]))
    assert _against_the_drive(bank, f"| x | `B/old/run/{name}`, `B/old/run/z.json` |\n") == want
    assert capsys.readouterr().out.count("NOT-IN-ARCHIVE") == want


def test_archive_root_compares_both_bank_paths_of_one_member(bank: dict[str, Path]) -> None:
    path, _ = _on_the_drive(bank, ("a.json", "a", "2026-11-20 02:22"))
    path.rename(path.with_name("x.tar"))
    for first, second, want in (("a", "a", 0), ("a", "b", 1), ("b", "a", 1)):
        _archive(bank, *(f"B/{top}/{_GONE}/a.json | Drive-Archive-1/x.tar | {_GONE}/a.json | {_sha(text)} | 2026-11-20 02:22\n"
                         for top, text in (("old", first), ("new", second))))
        assert _against_the_drive(bank, f"| x | `B/old/{_GONE}/a.json`, `B/new/{_GONE}/a.json` |\n") == want, (first, second)


@pytest.mark.parametrize("with_position", [True, False])
@pytest.mark.parametrize(("damage", "want"), [
    (lambda whole: whole, 0),
    (lambda _: b"", 1),
    (lambda whole: whole[:300], 1),                     # in the header
    (lambda whole: whole[:512], 1),                     # before the content
    (lambda whole: whole[:3 * 512 + 100], 1),           # behind the listed file, in the next one
    (lambda whole: whole[:3 * 512], 1),                 # the same, at the end of a block
    (lambda _: b"no tar at all" * 100, 1),
], ids=["whole", "empty", "header", "content", "later", "later, block", "text"])
def test_archive_root_with_a_damaged_tar_beside_a_good_manifest(bank: dict[str, Path], with_position: bool, damage: Any, want: int) -> None:
    """The manifest was made from the files before they were packed: it says nothing about the tar."""
    path, at = _on_the_drive(bank, ("a.json", "a", "2026-11-20 02:22"), ("b.json", "b" * 900, "2026-11-20 02:22"))
    path.with_name(path.name.replace(".tar", ".src.sha256")).write_text(f"{_sha('a')}  {_GONE}/a.json\n")
    path.write_bytes(damage(path.read_bytes()))
    _archive(bank, _line("a.json", "a").rstrip("\n") + (f" | {at['a.json']}\n" if with_position else "\n"))
    assert _against_the_drive(bank, "| x | `B/old/run/a.json` |\n") == want


def test_a_file_stored_as_a_hard_link_is_read_without_a_position_only(bank: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    path, _ = _on_the_drive(bank, ("z.json", "a", "2026-11-20 02:22"))
    with tarfile.open(path, "a") as tar:
        link = tarfile.TarInfo(f"{_GONE}/a.json")
        link.type, link.linkname, link.mtime = tarfile.LNKTYPE, f"{_GONE}/z.json", tar.getmembers()[0].mtime
        at = tar.offset
        tar.addfile(link)
    line = _line("a.json", "a").rstrip("\n")
    for position, want in (("", 0), (f" | {at}", 1)):
        _archive(bank, f"{line}{position}\n")
        assert _against_the_drive(bank, "| x | `B/old/run/a.json` |\n") == want, position
    out = capsys.readouterr().out
    assert out.count("NOT-IN-ARCHIVE") == 1
    assert f"{_GONE}/a.json cannot be read: " in out


def test_archive_root_without_the_drive_is_no_silent_pass(bank: dict[str, Path]) -> None:
    _archive(bank, _line("a.json", "a"))
    assert _against_the_drive(bank, "| x | `B/old/run/a.json` |\n") == 2


def test_a_position_saves_the_way_through_the_tar(bank: dict[str, Path]) -> None:
    """The largest tar has 3.9 million members, and to step through them takes two hours."""
    path, at = _on_the_drive(bank, ("z.json", "z", "2026-11-20 02:22"), ("a.json", "a", "2026-11-20 02:22"))
    line = _line("a.json", "a").rstrip("\n")
    _archive(bank, f"{line} | 0\n")                      # a wrong position is not made good by going on from there
    assert _against_the_drive(bank, "| x | `B/old/run/a.json` |\n") == 1
    whole = path.read_bytes()
    path.write_bytes(b"\xff" * 512 + whole[512:])      # nobody can step over the first member any more
    for position, want in ((f" | {at['a.json']}", 0), ("", 1), (" | 512", 1)):
        _archive(bank, f"{line}{position}\n")
        assert _against_the_drive(bank, "| x | `B/old/run/a.json` |\n") == want, position


def test_real_log_marks_every_archived_file(bank: dict[str, Path]) -> None:
    """Without any bank (as in CI): each line of the real archive list is cited, its stamp holds, and the
    row names the archive that the log's own table gives for that tar."""
    log = VES.DEFAULT_LOG
    text = log.read_text(encoding="utf-8")
    tars = dict(re.findall(r"^\| (X\d+) \| `([^`]+\.tar)` \|", text, re.MULTILINE))
    prefixes = VES.read_prefix_map(log, bank["root"])
    verifier = VES.Verifier(prefixes, VES.read_declared_tz(log))
    verifier.archive = VES.read_archive_list(log.with_name(log.stem + ".stamp-archive.txt"), prefixes)
    assert {e.tar for e in verifier.archive.values()} == set(tars.values())
    assert all(e.position is not None for e in verifier.archive.values())
    every = verifier.check_file(log)
    assert not [c for c in every if c.status == "DRIFT"]  # no bank here, so only an archived file can drift
    cites = [c for c in every if c.status == "ARCHIVED"]
    assert verifier.archive_used == set(verifier.archive)
    lines = text.splitlines()
    for c in cites:
        if c.detail.startswith("folder"):
            continue  # without a bank, every folder above an archived file looks archived
        key = next(k for k, tar in tars.items() if f"in {tar}: " in c.detail)
        after = lines[c.line - 1].split(f"`{c.token}`", 1)[1]
        assert re.search(r"archive (X\d+)", after), c
        assert re.search(r"archive (X\d+)", after).group(1) == key, c  # pyright: ignore[reportOptionalMemberAccess]


_OTHER_LISTS = sorted(p for p in VES.DEFAULT_LOG.parent.glob("*.stamp-archive.txt") if not p.name.startswith(VES.DEFAULT_LOG.stem))


@pytest.mark.parametrize("listed", _OTHER_LISTS, ids=lambda p: p.name.split(".")[0])
def test_other_records_mark_their_archived_files(bank: dict[str, Path], listed: Path) -> None:
    """As above for the other records with a list: every line is cited, its stamp holds, the record names
    exactly the tars of its list, and "archived" stands behind each such citation in the same paragraph."""
    record = listed.with_name(listed.name.removesuffix(".stamp-archive.txt") + ".md")
    text = record.read_text(encoding="utf-8")
    prefixes = VES.read_prefix_map(VES.DEFAULT_LOG, bank["root"])
    verifier = VES.Verifier(prefixes, VES.read_declared_tz(VES.DEFAULT_LOG))
    verifier.archive = VES.read_archive_list(listed, prefixes)
    assert set(re.findall(r"^\| `([^`]+\.tar)` \|", text, re.MULTILINE)) == {e.tar for e in verifier.archive.values()}
    assert all(e.position is not None for e in verifier.archive.values())
    every = verifier.check_file(record)
    assert not [c for c in every if c.status == "DRIFT"]
    assert verifier.archive_used == set(verifier.archive)
    lines = text.splitlines()
    for c in every:
        if c.status == "ARCHIVED" and not c.detail.startswith("folder"):
            rest = "\n".join([lines[c.line - 1].split(f"`{c.token}`", 1)[1], *lines[c.line:]])
            assert "archived" in rest.split("\n\n")[0], c


def test_archived_folder_and_the_names_beside_it(bank: dict[str, Path]) -> None:
    here = bank["one"] / "README.md"
    here.write_text("another file of that name")
    ok = bank["one"] / "living.log"
    body = (f"| x | `B/living.log` [`{_sha8(ok)}`], `B/old/run/`: `README.md` [`{_sha('a')[:8]}`] |\n")
    # Not listed: folder and name are both missing; the name is not compared with the bank's own README.md.
    rc, out, _ = _run(bank, body)
    assert rc == 1, out
    assert len(_status(out, "MISSING")) == 2, out
    assert not _status(out, "DRIFT"), out
    _archive(bank, _line("README.md", "a"))
    rc, out, _ = _run(bank, body)
    assert rc == 0, out
    assert len(_status(out, "ARCHIVED")) == 2, out
    assert "-- folder" in _status(out, "ARCHIVED")[0], out
    rc, out, _ = _run(bank, body.replace("B/old/run/", "B/old/ru/"))
    assert rc == 1, out  # a folder's name counts whole


@pytest.mark.parametrize("gone", ["B/old/run/", "B/old/run/x.json", "B/old/run/*.json", "B/old/run/x_{a,b}.json", "B/old/run/*/x.json"])
def test_names_after_a_missing_path_are_not_looked_up_elsewhere(bank: dict[str, Path], gone: str) -> None:
    here = bank["one"] / "README.md"
    here.write_text("another folder's file")
    rc, out, _ = _run(bank, f"| x | `B/living.log`, `{gone}`, `README.md` [`{_sha8(here)}`] |\n")
    assert rc == 1, out
    missing = _status(out, "MISSING")
    assert len(missing) == 2, out
    assert missing[1].endswith("/old/run/README.md"), out


@pytest.mark.parametrize("stamp", ["[`deadbeef`]", "[mtime 11-20 02:22]"])
def test_stamp_on_an_archived_folder_is_drift(bank: dict[str, Path], stamp: str) -> None:
    _archive(bank, _line("a.json", "a"))
    rc, out, _ = _run(bank, f"| x | `B/old/run/` {stamp} |\n")
    assert rc == 1, out
    assert "directory" in _status(out, "DRIFT")[0], out
