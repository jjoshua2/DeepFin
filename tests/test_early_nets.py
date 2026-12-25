"""The block against early Lc0 nets: its plan, its games, its seals and its words."""
from __future__ import annotations

import json
import math
import signal
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding import rep_fix
from chess_anti_engine.eval.serial_puct import Forest, Rules
from chess_anti_engine.moves import index_to_move, move_to_index
from chess_anti_engine.utils.claimable_outcome import is_game_over_for_rule, result_for_rule
from scripts import early_nets as e
from tests.test_serial_puct import Noise

BOOK = [(1600, "x0", f"{chess.STARTING_FEN} | e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6"), (1601, "x1", f"{chess.STARTING_FEN} | d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7")]


class RulesOnly(e.Umpire):
    """The umpire without tablebases (they are not in the repository): also ends a game at six men, as a draw."""

    def __init__(self) -> None:  # pyright: ignore[reportMissingSuperCall]  # it would open the tables
        pass

    def result(self, board):
        if is_game_over_for_rule(board, "threefold"):
            return result_for_rule(board, "threefold"), "rules"
        return ("1/2-1/2", "tablebase") if board.occupied.bit_count() <= 6 else None

    def exact(self, positions):
        return np.full(len(positions), math.nan)


def side(seen: list, searches: int = 4):
    def move(boards, positions):
        for b, p in zip(boards, positions, strict=True):
            assert b.fen().split()[:2] == p.board.fen().split()[:2]
            assert [m.from_square for m in reversed(b.move_stack[-8:])] == [m[0] for m in p.last]
        seen.append([b.copy() for b in boards])
        return Forest(positions, Noise(), Rules(searches)).moves()

    return move


@pytest.fixture(scope="module")
def games():
    with rep_fix.scoped(True):
        a, b = [], []
        out = e.play_games([side(a), side(b, searches=7)], BOOK, RulesOnly())
    assert out[0]["moves"] != out[1]["moves"]  # the sides differ, so it matters who moves
    return out, a, b


def test_the_plan():
    plan = e.cells()
    assert [c["wave"] for c in plan] == [1] * 3 + [2] * 4 + [3] * 3
    assert len({c["label"] for c in plan}) == 10
    assert all(c["a"] == {"net": "A-615", "temperature": 1.0} and c["b"]["temperature"] == 1.0 for c in plan[:3])
    assert {c["b"]["net"] for c in plan[:3]} == {"35162", "35631", "published-896"} == {c["b"]["net"] for c in plan[7:]}
    assert {c["a"]["net"] for c in plan[3:7]} == set(e.NETS)
    assert all(c["b"] == {"stockfish": "n1024"} for c in plan[3:7])
    assert all(c[x]["temperature"] == e.OWN_TEMPERATURE[c[x]["net"]] for c in plan[7:] for x in "ab")
    s = e.settings_of(plan[3], {"syzygy": "/a:/b"}, None)
    assert (s["searches"], s["openings"], s["stockfish"][1]) == (64, 200, 1024)
    assert ["SyzygyPath", "/a:/b"] in s["stockfish"][2]
    assert e.settings_of(plan[0], {"syzygy": "/a:/b"}, None)["stockfish"] is None


def test_every_opening_is_played_with_both_colours_and_each_side_moves_its_own_men(games):
    out, a, b = games
    assert [(g["opening"], g["a_is_white"]) for g in out] == [(1600, True), (1600, False), (1601, True), (1601, False)]
    assert all(len(g["moves"]) == len(g["values"]) for g in out)
    asked = [sorted(tuple(m.uci() for m in x.move_stack) for ply in seen for x in ply) for seen in (a, b)]
    want: tuple[list, list] = ([], [])
    for g in out:
        board = e.opening_board(next(line for n, _, line in BOOK if n == g["opening"]))
        for u in g["moves"]:
            want[board.turn != g["a_is_white"]].append(tuple(m.uci() for m in board.move_stack))
            board.push_uci(u)
        assert RulesOnly().result(board) == (g["result"], g["why"])
    assert asked == [sorted(x) for x in want]


def test_points_are_side_as():
    assert [e.score_of({"result": r, "a_is_white": w}) for r, w in (("1-0", True), ("1-0", False), ("0-1", False), ("1/2-1/2", False))] == [1, 0, 1, 0.5]


def test_a_game_that_does_not_end_is_a_draw_and_an_illegal_move_ends_the_cell(monkeypatch):
    monkeypatch.setattr(e, "MAX_PLIES", 6)
    with rep_fix.scoped(True):
        out = e.play_games([side([]), side([])], BOOK[:1], RulesOnly())
        assert {(g["result"], g["why"], len(g["moves"])) for g in out} == {("1/2-1/2", "length", 6)}
        for g in out:
            e.recount(g, BOOK[0][2], RulesOnly())

        def wrong(boards, _positions):
            return [move_to_index(chess.Move.from_uci("e2e4" if b.turn else "e7e5"), b) for b in boards], [None] * len(boards)

        with pytest.raises(RuntimeError, match="not legal"):
            e.play_games([wrong, wrong], BOOK[:1], RulesOnly())


def test_a_game_that_goes_on_after_its_end_is_refused():
    shuffle = ["f3g1", "f6g8", "g1f3", "g8f6"] * 2  # the opening's own last two positions count as their first time
    game = {"opening": 1600, "moves": shuffle[:7], "result": "1/2-1/2", "why": "rules"}
    e.recount(game, BOOK[0][2], RulesOnly())
    with pytest.raises(ValueError, match="after its end"):  # one move more is again the third time, so the end alone looks right
        e.recount({**game, "moves": shuffle}, BOOK[0][2], RulesOnly())


def test_a_signal_ends_a_process_wherever_it_arrives():
    """Inside a weakref callback Python drops SystemExit; a rehearsal met it."""
    code = """import signal, weakref
from scripts import early_nets as e
class X: pass
e._ends_at_a_signal(lambda: print("cleared", flush=True))
x = X(); r = weakref.ref(x, lambda _: signal.raise_signal(signal.SIGTERM)); del x
print("goes on", flush=True)"""
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(e.__file__).parents[1], capture_output=True, text=True, timeout=60, check=False)
    assert (done.stdout, done.returncode) == ("cleared\n", 128 + signal.SIGTERM), done.stderr


# ── Seals ──────────────────────────────────────────────────────────────────


@pytest.fixture
def cell(tmp_path, monkeypatch, games):
    book = tmp_path / "book.jsonl"
    book.write_text("".join(json.dumps({"id": i, "line": line}) + "\n" for _, i, line in BOOK))
    monkeypatch.setattr(e, "BOOK_SHA", e.tm._sha(book))
    monkeypatch.setattr(e, "OPENINGS", (0, 2))
    monkeypatch.setattr(e.tm, "_seal", lambda p, d: p.write_text(json.dumps(d)))
    inputs, out, c = tmp_path / "in", tmp_path / "out", e.cells()[0]
    inputs.mkdir()
    start = {"revision": "0" * 40, "torch": "t", "syzygy": "/a:/b", "book": str(book), "stockfish": "/s"}
    (inputs / "start.json").write_text(json.dumps(start))
    folder = out / "cells" / c["label"]
    folder.mkdir(parents=True)
    rows = [{**g, "opening": g["opening"] - 1600} for g in games[0]]
    report = {"settings": e.settings_of(c, start, None), "agreement": {"A-615": {}, "35162": {}}, "device": "cuda", "torch": "t"}

    def write(rows=rows, **changed):
        (folder / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in rows))
        (folder / "report.json").write_text(json.dumps({**report, **changed}))

    write()
    return c, inputs, out, rows, write


def test_a_cell_is_sealed_after_its_games_were_played_through_again(cell):
    c, inputs, out, rows, _ = cell
    scores = e.audit(c, inputs, out, None, RulesOnly())
    assert scores == {i: sum(e.score_of(g) for g in rows if g["opening"] == i) / 2 for i in (0, 1)}
    assert e.sealed(out, c)
    assert e.audit(c, inputs, out, None) == scores
    games = out / "cells" / c["label"] / "games.jsonl"
    games.write_text(games.read_text().replace('"x0"', '"x9"', 1))
    with pytest.raises(ValueError, match="evidence changed"):
        e.audit(c, inputs, out, None)


OTHER = {"1-0": "0-1", "0-1": "1-0", "1/2-1/2": "1-0"}


@pytest.mark.parametrize(("change", "why"), [
    (lambda r: r[:-1], "KeyError"), (lambda r: [*r, r[0]], "twice"), (lambda r: [{**r[0], "result": OTHER[r[0]["result"]]}, *r[1:]], "another end"),
    (lambda r: [{**r[0], "moves": r[0]["moves"][:-1]}, *r[1:]], "another end"), (lambda r: [{**r[0], "id": "x1"}, *r[1:]], "another opening"),
    (lambda r: [*r, {**r[0], "opening": 7}], "outside the plan")])
def test_games_that_are_not_the_plans_are_not_sealed(cell, change, why):
    c, inputs, out, rows, write = cell
    write(change(rows))
    with pytest.raises((ValueError, KeyError)) as error:
        e.audit(c, inputs, out, None, RulesOnly())
    assert why in repr(error)
    assert not e.sealed(out, c)


@pytest.mark.parametrize(("changed", "why"), [({"device": "cpu"}, "device or PyTorch"), ({"torch": "other"}, "device or PyTorch"),
                                              ({"agreement": {"A-615": {}}}, "without its check"), ({"settings": {}}, "other settings")])
def test_a_cell_played_otherwise_is_not_sealed(cell, changed, why):
    c, inputs, out, _, write = cell
    write(**changed)
    with pytest.raises(ValueError, match=why):
        e.audit(c, inputs, out, None, RulesOnly())
    write()
    with pytest.raises(ValueError, match="other settings"):  # a rehearsal is not the cell, nor the cell a rehearsal
        e.audit(c, inputs, out, [2, 8], RulesOnly())


# ── The check of the nets before play ──────────────────────────────────────


def test_a_net_that_is_read_wrongly_is_noticed():
    with rep_fix.scoped(True):
        rows = [{"fen": chess.STARTING_FEN, "moves": line.split("|")[1].split()} for _, _, line in BOOK]
        net = Noise()

        def reference(change=lambda b, p, v: (p, v)):
            out = []
            for r in rows:
                b = e.opening_board(f"{r['fen']} | {' '.join(r['moves'])}")
                p = e_position(b)
                legal = p.board.legal_move_indices()
                scores, values = net([p], [legal])
                w = np.exp(scores[0] - scores[0].max())
                prior = {index_to_move(int(i), b).uci(): float(x) for i, x in zip(legal, w / w.sum(), strict=True)}
                prior, value = change(b, prior, float(values[0]))
                out.append({**r, "prior": prior, "value": value})
            return {"positions": out, "said_by": "itself"}

        good = e.compare(net, reference())
        assert max(good["prior"], good["value"]) < 1e-12
        assert good["same_first_move"] == 1
        assert e.compare(net, reference(lambda b, p, v: (p, -v)))["value"] > e.AGREE
        turned = e.compare(net, reference(lambda b, p, v: (dict(zip(p, [*list(p.values())[1:], next(iter(p.values()))], strict=True)), v)))
        assert turned["prior"] > e.AGREE
        assert turned["same_first_move"] < 1
        with pytest.raises(ValueError, match="other legal moves"):
            e.compare(net, reference(lambda b, p, v: (dict(list(p.items())[1:]), v)))


def e_position(board):
    from chess_anti_engine.eval.foreign_nets import Position

    return Position.from_board(board)


# ── The words ──────────────────────────────────────────────────────────────


def scores(point: float, n: int = 200) -> dict[int, float]:
    """Openings whose mean is worth ``point`` Elo."""
    p = 1 / (1 + 10 ** (-point / 400))
    half = np.random.default_rng(1).permutation(n) < n / 2
    spread = min(p, 1 - p, 0.25)
    return {i: p + (spread if half[i] else -spread) for i in range(n)}


def reading(small: float, large: float, published: float, suffix: str = "") -> dict[str, dict[int, float]]:
    return {f"A-615_{k}{suffix}": scores(x) for k, x in (("35162", small), ("35631", large), ("published-896", published))}


def test_a_lead_is_the_elo_of_the_mean_with_openings_as_its_unit():
    x = e.lead(dict(enumerate([1.0, 0.5, 0.75, 0.75])))
    assert x["point"] == pytest.approx(400 * math.log10(3))
    assert x["se"] == pytest.approx(400 / math.log(10) / 0.1875 * np.std([1, 0.5, 0.75, 0.75], ddof=1) / 2)
    assert e.lead({0: 1.0, 1: 1.0})["point"] is None


@pytest.mark.parametrize(("small", "large", "word", "clear"), [
    (-60, -160, "LESS FROM A GAME", True), (-10, -120, "LESS FROM A GAME", False), (60, -60, "MORE FROM A GAME", True), (10, -60, "MORE FROM A GAME", False),
    (120, 40, "FOUR TIMES AS MUCH FROM A GAME", True), (120, 5, "FOUR TIMES AS MUCH FROM A GAME", False), (120, 0, "MORE FROM A GAME", False), (0, -120, "LESS FROM A GAME", False),
    (-20, 20, "UNREAD", False),
    (60, 120, "UNREAD", False), (-120, -60, "UNREAD", False)])
def test_what_a_game_teaches(small, large, word, clear):
    out = e.read(reading(small, large, -230))
    assert (out["word"], out["clear"], out["published"]) == (word, clear, "CARD USE")


def test_the_factor_runs_from_one_net_to_the_other():
    def factor(small, large):
        return e.read(reading(small, large, -230))["factor"]

    assert factor(60, -60) == pytest.approx(math.sqrt(2_352_568 * 10_007_270) / 2_361_600)
    assert factor(1e-6, -60) == pytest.approx(1, abs=0.01)
    assert factor(60, -1e-6) == pytest.approx(4.24, abs=0.01)
    low, high = e.read(reading(10, -10, -230))["factor_at_the_intervals_ends"]
    assert low == pytest.approx(0.996, abs=0.001)
    assert high == pytest.approx(4.237, abs=0.001)


@pytest.mark.parametrize(("theirs", "word"), [(170, "LEVEL AT EQUAL WORK"), (190, "CARD USE"), (335, "CARD USE"), (355, "MORE FROM A ROW")])
def test_the_published_nets_lead(theirs, word):
    assert e.read(reading(0.1, -50, -theirs))["published"] == word


def test_a_sweep_leaves_only_its_own_word_unread():
    swept = dict.fromkeys(range(200), 0.0)
    out = e.read({**reading(120, 40, 0), "A-615_published-896": swept})
    assert (out["word"], out["published"]) == ("FOUR TIMES AS MUCH FROM A GAME", "UNREAD")
    out = e.read({**reading(120, 40, -230), "A-615_35162": swept})
    assert (out["word"], out["published"]) == ("UNREAD", "CARD USE")


def test_the_later_waves_report_and_do_not_decide():
    first = reading(60, -60, -230)
    alone = e.read(first)
    assert "through_stockfish" not in alone
    assert "at_own_temperature" not in alone
    rung = {f"{k}_n1024": scores(x) for k, x in (("A-615", 0), ("35162", -40), ("35631", 200), ("published-896", 150))}
    out = e.read({**first, **rung, **reading(-60, -160, -230, "_own-temperature")})
    assert {k: out[k] for k in ("word", "clear", "published", "factor")} == {k: alone[k] for k in ("word", "clear", "published", "factor")}
    through = out["through_stockfish"]
    assert through["35162"]["lead_through_stockfish"] == pytest.approx(40)
    assert through["35162"]["agrees"]
    assert not through["35631"]["agrees"]
    assert out["at_own_temperature"]["word"] == "LESS FROM A GAME"
    assert out["at_own_temperature"]["same_words"] is False
    assert e.read({**first, **reading(60, -60, -230, "_own-temperature")})["at_own_temperature"]["same_words"] is True


def test_the_error_through_stockfish_takes_off_what_an_opening_does_to_both():
    same = {f"{k}_n1024": scores(0) for k in e.NETS}
    assert e.read({**reading(60, -60, -230), **same})["through_stockfish"]["35162"]["interval"] == pytest.approx([0, 0], abs=1e-9)


def test_without_the_first_wave_there_is_no_word():
    cells = reading(60, -60, -230)
    cells.pop("A-615_35631")
    assert e.read(cells)["word"] == "UNREAD"
    assert e.read({k: {0: 1.0, 1: 1.0} for k in reading(0, 0, 0)})["word"] == "UNREAD"


# ── The commands ───────────────────────────────────────────────────────────


def test_the_registered_cells_are_not_played_on_the_processor(tmp_path):
    base = ["play", "--inputs", str(tmp_path), "--out", str(tmp_path / "o")]
    for extra in ([], ["--wave", "1", "--device", "cpu"]):
        with pytest.raises(SystemExit) as stop:
            e.main([*base, *extra])
        assert stop.value.code == 2
    assert not (tmp_path / "o").exists()


def test_only_the_named_revision_plays(tmp_path):
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                              capture_output=True, text=True, check=True).stdout.strip()

    git("init", "-q")
    (tmp_path / "code.py").write_text("1")
    git("add", "code.py")
    git("commit", "-q", "-m", "one")
    head = git("rev-parse", "HEAD")
    e.needs_revision(tmp_path, head)
    with pytest.raises(ValueError, match="the start record names"):
        e.needs_revision(tmp_path, "0" * 40)
    (tmp_path / "code.py").write_text("2")
    with pytest.raises(ValueError, match="has changes"):
        e.needs_revision(tmp_path, head)


def test_a_wave_asks_for_its_revision_before_it_makes_a_folder(tmp_path):
    start = {"revision": "0" * 40, "torch": "t", "syzygy": "/a:/b", "book": "/c", "stockfish": "/s"}
    (tmp_path / "start.json").write_text(json.dumps(start))
    with pytest.raises(ValueError, match="the start record names"):
        e.play_wave(tmp_path, tmp_path / "out", 1, "cpu", [1, 2])
    assert not (tmp_path / "out").exists()


def test_next_names_the_first_wave_with_an_open_cell(tmp_path, capsys):
    want = []
    for c in e.cells():
        e.main(["next", "--inputs", str(tmp_path), "--out", str(tmp_path)])
        want.append(str(c["wave"]))
        (tmp_path / "cells" / c["label"]).mkdir(parents=True)
        (tmp_path / "cells" / c["label"] / "DONE").touch()
    e.main(["next", "--inputs", str(tmp_path), "--out", str(tmp_path)])
    assert capsys.readouterr().out.split("\n") == [*want, "", ""]


def test_the_card_is_asked_for_with_the_whole_need():
    assert e.NEED_MIB >= 4 * (e.CAP_MIB + 700)
    assert max(sum(c["wave"] == w for c in e.cells()) for w in (1, 2, 3)) == 4
