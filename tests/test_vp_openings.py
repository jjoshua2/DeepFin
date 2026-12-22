"""The builder of run VP's opening book on a handful of games: which lines it reads, which meet the training split and are left
out, the order they are taken in, and that the same inputs give the same bytes."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from chess_anti_engine.simple_rl.openings import STANDARD_FEN, BookLine
from scripts import vp_openings as vo

RUY = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O"
QGD = "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 h6 7. Bh4 b6 8. cxd5 Nxd5"
SLAV = "1. d4 d5 2. c4 c6 3. Nf3 Nf6 4. Nc3 dxc4 5. a4 Bf5 6. e3 e6 7. Bxc4 Bb4 8. O-O O-O"
ENGLISH = "1. c4 e5 2. Nc3 Nf6 3. Nf3 Nc6 4. g3 d5 5. cxd5 Nxd5 6. Bg2 Nb6 7. O-O Be7 8. d3 O-O"
LATE_RUY = "1. Nf3 Nc6 2. e4 e5 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O"  # the same last position


def _line(movetext: str) -> BookLine:
    line = vo.book_line(movetext)
    assert line is not None
    return line


def _raw(path: Path, games: list[tuple[int, str]]) -> Path:
    text = "".join(f'[Event "x"]\n[Annotator "depth=20 eval={cp:+d}"]\n\n{moves} *\n\n' for cp, moves in games)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(vo.MEMBER, text)
    return path


def _split(folder: Path, train: list[str], held: list[str]) -> Path:
    folder.mkdir(exist_ok=True)
    for name, rows in (("train.jsonl", train), ("eval.jsonl", held)):
        (folder / name).write_text("".join(json.dumps({"book": 1, "line": x}) + "\n" for x in rows))
    return folder


def test_a_book_line_is_exactly_sixteen_legal_plies():
    line = _line(RUY)
    assert (line.book, line.root_fen, len(line.moves), line.moves[:3]) == (3, STANDARD_FEN, 16, ("e2e4", "e7e5", "g1f3"))
    assert vo.book_line(RUY + " *") == line
    assert vo.book_line(RUY.rsplit(" ", 1)[0]) is None  # 15 plies
    assert vo.book_line(RUY + " 9. h3") is None
    assert vo.book_line(RUY.replace("Bb3", "Bb4")) is None  # illegal


def test_a_line_that_meets_the_split_is_found_from_either_side():
    pool = [_line(x) for x in (RUY, QGD, SLAV)]
    short = BookLine(book=1, root_fen=STANDARD_FEN, moves=_line(RUY).moves[:6])
    assert vo.meets(pool, [short]) == {0}  # the training line ends on the pool line's path
    longer = BookLine(book=1, root_fen=STANDARD_FEN, moves=(*_line(QGD).moves, "c3d5"))
    assert vo.meets(pool, [longer]) == {1}  # the pool line's last position lies on the training line's path
    assert vo.meets(pool, [_line(LATE_RUY)]) == {0}  # reached in another order
    assert vo.meets(pool, [_line(ENGLISH)]) == set()  # an early position in common alone is no meeting


def test_the_book_is_the_first_lines_of_the_ranking_that_pass(tmp_path, monkeypatch):
    games = [(10, RUY), (0, QGD), (59, SLAV), (60, ENGLISH), (-1, ENGLISH), (30, QGD), (20, "1. e4 e5"), (12, LATE_RUY)]
    raw = _raw(tmp_path / "raw.zip", games)
    monkeypatch.setattr(vo, "LINES", 2)
    free, count = vo.build(raw, _split(tmp_path / "none", [], []))
    ranked = sorted((_line(x) for x in (RUY, QGD, SLAV, LATE_RUY)),
                    key=lambda x: hashlib.sha256(f"{vo.SALT}\n{x.line}".encode()).hexdigest())
    ends = {_line(RUY).line, _line(LATE_RUY).line}  # one last position: only the first of the two may be taken
    want = [x for i, x in enumerate(ranked) if not (x.line in ends and any(y.line in ends for y in ranked[:i]))]
    assert free == want[:2]
    assert (count["read"], count["in_range"], count["not_16_legal_plies"], count["distinct"]) == (8, 6, 1, 4)
    blocked, _ = vo.build(raw, _split(tmp_path / "one", [_line(QGD).line], []))
    assert {x.line for x in blocked} == {_line(SLAV).line, next(x.line for x in ranked if x.line in ends)}
    with pytest.raises(ValueError, match="only 1 of 2 lines"):
        vo.build(raw, _split(tmp_path / "more", [_line(QGD).line], [_line(SLAV).line]))


def test_a_later_book_meets_no_avoided_one_and_has_an_order_of_its_own(tmp_path, monkeypatch):
    raw, none = _raw(tmp_path / "raw.zip", [(1, RUY), (2, QGD), (3, SLAV), (4, ENGLISH)]), _split(tmp_path / "s", [], [])
    monkeypatch.setattr(vo, "LINES", 1)
    first, _ = vo.build(raw, none)
    used = tmp_path / "used.jsonl"
    used.write_text(json.dumps({"id": "x", "book": 3, "line": first[0].line}) + "\n")
    bare = tmp_path / "bare.txt"  # the same position in another order, as a match's list writes it
    bare.write_text(_line(LATE_RUY).line + "\n")
    monkeypatch.setattr(vo, "LINES", 4)
    monkeypatch.setattr(vo, "POOL", 4)
    orders = {tuple(x.line for x in vo.build(raw, none, salt)[0]) for salt in ("a", "b", "c", vo.SALT)}
    assert len(orders) > 1
    want = {_line(x).line for x in (RUY, QGD, SLAV, ENGLISH)} - {first[0].line, _line(RUY).line}
    monkeypatch.setattr(vo, "LINES", len(want))
    later, count = vo.build(raw, none, "another", [used, bare])
    assert {x.line for x in later} == want
    assert "meets_the_split" not in count
    for text in ("", "no opening\n", "fen | \n"):
        bare.write_text(text)
        with pytest.raises(ValueError, match="holds"):
            vo.build(raw, none, "another", [bare])


def test_the_command_refuses_other_inputs_and_writes_the_same_bytes(tmp_path, monkeypatch, capsys):
    raw, split = _raw(tmp_path / "raw.zip", [(1, RUY), (2, QGD), (3, SLAV)]), _split(tmp_path / "s", [], [])
    monkeypatch.setattr(vo, "LINES", 2)

    def run(name: str, *more: str) -> dict:
        monkeypatch.setattr("sys.argv", ["vp_openings.py", "--raw", str(raw), "--split", str(split), "--out", str(tmp_path / name), *more])
        assert vo.main() == 0
        return json.loads(capsys.readouterr().out)

    with pytest.raises(ValueError, match="not the registered file"):
        run("a.jsonl")
    monkeypatch.setattr(vo, "RAW_SHA", vo.sha(raw))
    monkeypatch.setattr(vo, "SPLIT_SHA", {k: vo.sha(split / k) for k in vo.SPLIT_SHA})
    said = [run(x) for x in ("a.jsonl", "b.jsonl")]
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert said[0]["sha256"] == vo.sha(tmp_path / "a.jsonl") == said[1]["sha256"]
    rows = [json.loads(x) for x in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert [set(x) for x in rows] == [{"id", "book", "line"}] * 2
    with pytest.raises(FileExistsError):  # an existing book is never written over
        run("a.jsonl")
    assert set(said[0]) & {"salt", "avoided"} == set()  # VP's own output is as it was
    used = tmp_path / "used.jsonl"
    used.write_text(json.dumps({"line": _line(ENGLISH).line}) + "\n")
    for wrong in (["--salt", "x"], ["--avoid", str(used)]):  # a new order over old openings; VP's order over others
        with pytest.raises(ValueError, match="another salt than VP's needs --avoid"):
            run("c.jsonl", *wrong)
    orders = {salt: [x.line for x in vo.build(raw, split, salt, [used])[0]] for salt in ("a", "b", "c", "d", vo.SALT)}
    salt = next(x for x in orders if orders[x] != orders[vo.SALT])
    (tmp_path / "more").mkdir()
    same_name = tmp_path / "more/used.jsonl"  # both stand in the output
    same_name.write_text(_line(ENGLISH).line + "\n")
    later = run("c.jsonl", "--salt", salt, "--avoid", str(used), "--avoid", str(same_name))
    assert (later["salt"], later["avoided"], later["lines"]) == (salt, [["used.jsonl", vo.sha(used)], ["used.jsonl", vo.sha(same_name)]], 2)
    assert [json.loads(x)["line"] for x in (tmp_path / "c.jsonl").read_text().splitlines()] == orders[salt]
