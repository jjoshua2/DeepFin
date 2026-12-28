"""docs/experiments/2026-12-28-trainer-holds-its-memory.md: card test 1 reads made-up runs as the record says. The rehearsal of the whole test is in
tests/test_trainer_holds_rehearsal.py."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_catch_up_record import _load

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs/experiments/2026-12-28-trainer-holds-its-memory.md"
TOOL = REPO / "docs/experiments/source/2026-12-28-trainer-holds-its-memory/holdtest.py.txt"
SHORT = ["short-015", "short-110", "short-180", "short-300", "short-400", "short-510"]


@pytest.fixture(scope="module")
def tool() -> Any:
    return _load("holdtest", TOOL)


def test_the_record_says_what_the_tool_does(tool: Any) -> None:
    text = RECORD.read_text()
    said = [x.split(" | ") for x in text.splitlines() if x.startswith("| ") and x[2].isdigit()]
    assert [x[0] for x in said] == [f"| {k}" for k in range(1, 8)]
    assert {x[2].strip("* ") for x in said} == set(tool.FOLLOWS)
    assert "last batches of " + ", ".join(map(str, tool.SIZES[:-1])) + f" and {tool.SIZES[-1]} rows" in text
    assert "\nsetsid --wait holdtest.py run --inputs INPUTS --out NEW_FOLDER --code PINNED_WORKTREE --marker OWNERS_MARKER --was " in text
    assert (tool.FULL, tool.FIRST, tool.GAMES, tool.SEVERAL, tool.AT_WORK) == (12, "short-490", 8, 2, 0.25)
    for words in ("twelve full batches and a last one of 490 rows", "eight times as many games", "in two or more of the seven learn steps", "a quarter of a processor or more"):
        assert words in text
    for value, words in ((tool.STAND, "does not run at all for {:.0f} s or more"), (tool.LONG, "the waits of a learn step are {:.0f} s or more together"),
                         (tool.STUCK_S, "If it stands for {:.0f} s beside the players at work"),
                         (tool.BREAK_S, "they rest until it goes on, for {:.0f} s at most"), (tool.LET_THROUGH, "was not answered within {:.0f} s"), (tool.SLOW, "takes more than {:.0f} s without its waits"), (tool.SHORTER, "add up to more than {:.0f} s"), (tool.LEAST_GIB, "less than {:.0f} GiB of the machine's memory are free"), (tool.MINUTES, "never more than {:.0f}"), (2 * tool.STAND, "no stamp comes for {:.0f} s")):
        assert words.format(value) in text
    (p1, c1), (p2, c2), (p3, c3) = ([mib for _, mib in tool.NEW[when]] for when in ("beside", "at rest", "later"))
    assert f"{p1} MiB pinned, {c1:,} MiB of the card" in text
    assert f"{p2} MiB pinned and {c2:,} MiB of the card at once, {p3} and {c3:,} MiB half a minute later" in text


# ── Its rule, on made-up runs ──────────────────────────────────────────────


class Made:
    """What the processes of a run write, for a run in which nothing goes wrong but what ``more`` says."""

    def __init__(self, tool: Any) -> None:
        self.tool, self.t, self.rows, self.stands, self.asked = tool, 100.0, [], [], {"card": 40, "pinned": 9}
        self.ticks = np.zeros(6)

    def says(self, what: str, **more: Any) -> None:
        self.rows.append({"t": self.t, "who": "", "what": what, **more})

    def passes(self, seconds: float, work: float = 0.9, stands: bool = False) -> None:
        if stands:
            self.stands.append([self.t, self.t + seconds, "dxgvmb_send_sync_msg"])
        for _ in range(round(seconds)):
            self.says("work", ticks=[int(x) for x in self.ticks])
            self.t += 1.0
            self.ticks += work * os.sysconf("SC_CLK_TCK")

    def learns(self, name: str, work: float = 0.9, never_ends: bool = False, seconds: float = 2, **wrong: tuple[int, int, float]) -> None:
        """``wrong``: by the part of the learn step, the requests for memory of the card and of pinned memory, and the seconds that the first thread stood."""
        updates = 279 if name == "whole" else self.tool.FULL + 1
        self.says("learn", at="begins", step=name, updates=updates)
        for part, marks in (("rows", ["begins"]), ("rebuild", ["trainer_build_started", "trainer_built", "updates_started", "update"]), ("updates", ["first_update", *["update"] * (updates - 3)]),
                            ("last_batch", ["update", "update"]), ("readings", ["last_update"])):
            for m in marks:
                self.says("mark", name=m, **self.asked)
            card, pinned, stood = wrong.get(part, (0, 0, 0.0))
            self.asked = {"card": self.asked["card"] + card, "pinned": self.asked["pinned"] + pinned}
            if stood:
                self.passes(stood, work, stands=True)
                if never_ends:
                    return
            self.passes(seconds, work)
        self.says("mark", name="ends", **self.asked)
        self.says("learn", at="ends", step=name, last=23, holds=None, average="its net", resident_mib=5000)

    def asks(self, when: str, *seconds: float, new: int = 1) -> None:
        for (kind, mib), s in zip(self.tool.NEW[when], seconds, strict=False):
            self.says("asks", at="begins", kind=kind, mib=mib, when=when)
            self.t += s
            self.says("asks", at="ends", kind=kind, mib=mib, when=when, s=s, new=new)

    def rests(self, at_once: float = 0.1, all_: bool = True) -> None:
        self.says("rest", at="begins", all=all_)
        self.asks("at rest", at_once, at_once)
        self.asks("later", at_once, at_once)
        self.t += 60
        self.says("rest", at="ends")
        self.says("done")

    def word(self, why: str | None = None, net: str = "its net", killed: bool = False) -> dict[str, Any]:
        if not killed:
            self.says("ends", why=why, over=self.t, stands=self.stands, left=[])
        rows = [json.loads(json.dumps(r)) for r in self.rows]
        out = self.tool.word(self.tool.facts(rows, {"average": net, "players": 6}))
        assert list(self.tool.table(out))
        assert out["word"] in self.tool.FOLLOWS
        return out


def _run(tool: Any, wrong: dict[str, dict[str, Any]] | None = None, rests: dict[str, Any] | None = None, counted: int = 1) -> Made:
    """All eight learn steps, a request beside play, and the minute at rest."""
    made = Made(tool)
    made.learns("short-490", rebuild=(120, 300, 0.0), **(wrong or {}).get("short-490", {}))
    for name in (*SHORT, "whole"):
        made.learns(name, **(wrong or {}).get(name, {}))
    made.asks("beside", 4.0, 0.0, new=counted)
    made.rests(**(rests or {}))
    return made


def test_without_a_request_and_without_a_wait_it_goes_on(tool: Any) -> None:
    out = _run(tool).word()
    assert (out["word"], out["players_at_rest"], out["notes"]) == ("GO ON", "LET THROUGH", [])
    assert out["asked"] == {"before": {}, "after": {}}  # what the reserve itself asks for, in the first learn step, is not among them
    assert [s["step"] for s in out["steps"]] == ["short-490", *SHORT, "whole"]
    assert all(s["parts"]["rows"]["seconds"] == 2.0 for s in out["steps"])
    assert all(len(s["players"]) == 6 and min(s["players"]) == pytest.approx(0.9, abs=0.02) for s in out["steps"])


@pytest.mark.parametrize(("wrong", "word", "note"), [
    ({"short-110": {"rebuild": (1, 0, 0.0)}}, "FIRST UPDATE ONLY", "the count decides"),
    ({"short-110": {"rebuild": (1, 0, 80.0)}}, "FIRST UPDATE ONLY", None),
    ({"short-015": {"last_batch": (0, 2, 0.0)}}, "GO ON, REPAIR THE END", "the count decides"),
    ({"short-015": {"last_batch": (3, 0, 45.0)}}, "GO ON, REPAIR THE END", None),
    ({"short-490": {"readings": (1, 0, 0.0)}}, "GO ON, REPAIR THE END", "the count decides"),
    ({"short-110": {"rebuild": (1, 0, 0.0)}, "whole": {"readings": (1, 0, 0.0)}}, "FIND THE REQUEST", "both before and after"),
    ({"whole": {"updates": (0, 0, 80.0)}}, "GO ON", "taken for an accident"),
    ({"short-110": {"rebuild": (0, 0, 80.0)}, "whole": {"readings": (0, 0, 80.0)}}, "UNREAD", "2 learn steps with long waits are no accident"),
    ({"whole": {"updates": (0, 0, 80.0)}, "short-110": {"rows": (0, 0, 29.0)}, "short-300": {"rows": (0, 0, 29.0)}}, "GO ON", "taken for an accident"),
    ({"whole": {"updates": (0, 0, 21.0)}, "short-110": {"rows": (0, 0, 21.0)}, "short-300": {"rows": (0, 0, 21.0)}}, "UNREAD", "the shorter waits are 63 s together, more than 60"),
    ({"short-490": {"updates": (0, 0, 61.0)}}, "UNREAD", "the shorter waits are 61 s together, more than 60"),  # the key is on in that one, too
    ({"whole": {"seconds": 29}}, "GO ON", None),
    ({"whole": {"seconds": 31}}, "UNREAD", "whole took 155 s without its waits, more than 150"),
    ({"short-300": {"seconds": 31}}, "UNREAD", "short-300 took 155 s without its waits, more than 150"),
    ({"whole": {"seconds": 29, "updates": (0, 0, 80.0)}}, "GO ON", "taken for an accident"),
    ({"whole": {"seconds": 31, "rebuild": (1, 0, 80.0)}}, "FIRST UPDATE ONLY", "whole took 155 s without its waits, more than 150"),
    ({"whole": {"updates": (0, 0, 29.0)}, "short-400": {"readings": (0, 0, 29.0)}}, "GO ON", None),
    ({"whole": {"updates": (0, 0, 31.0)}, "short-400": {"readings": (0, 0, 31.0)}}, "FIND THE REQUEST", "something else waits"),
    ({"whole": {"rebuild": (0, 0, 31.0)}, "short-400": {"rows": (0, 0, 31.0)}}, "FIRST UPDATE ONLY", "something else waits"),
])
def test_the_word_when_requests_and_seconds_agree_and_when_they_do_not(tool: Any, wrong: dict[str, dict[str, Any]], word: str, note: str | None) -> None:
    out = _run(tool, wrong).word()
    assert out["word"] == word
    assert (note is None and out["notes"] == []) or (note is not None and note in " ".join(out["notes"]))


def test_each_long_wait_that_the_word_does_not_speak_of_is_named(tool: Any) -> None:
    """Beside the word when it is the whole learn step's: what only that one does can happen only once in the plan."""
    out = _run(tool, {"short-110": {"rebuild": (0, 0, 80.0)}, "whole": {"readings": (0, 0, 70.0)}}).word()
    assert out["notes"][:2] == ["short-110 waited 80 s before its first update and asked for nothing there", "whole waited 70 s after its first update and asked for nothing there"]
    assert (out["word"], out["but"]) == ("UNREAD", None)
    out = _run(tool, {"short-110": {"rebuild": (1, 0, 80.0)}, "whole": {"readings": (0, 0, 70.0)}}).word()
    assert (out["word"], out["but"]) == ("FIRST UPDATE ONLY", "the whole learn step waited long")
    out = _run(tool, {"short-110": {"readings": (0, 0, 70.0)}}).word()
    assert (out["word"], out["but"]) == ("GO ON", None)
    assert out["notes"] == ["short-110 waited 70 s after its first update and asked for nothing there", "one learn step with long waits is taken for an accident"]


def test_a_run_is_read_again_beside_its_own_word(tool: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The last line is the word, and the run's own decision stays: a later program may say another word of the same run."""
    made = _run(tool, {"whole": {"readings": (0, 0, 70.0)}})
    made.says("ends", why=None, over=made.t, stands=made.stands, left=[])
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made.rows))
    (tmp_path / "conductor.json").write_text(json.dumps({"known": {"average": "its net", "players": 6}}))
    (tmp_path / "decision.json").write_text("its own")
    assert tool.main(["read", "--out", str(tmp_path)]) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[-1].split(" ", 2)[2].startswith("GO ON, BUT the whole learn step waited long -> ")
    assert "learn steps with long waits: whole. The waits of the others: 0 s together. The slowest learn step without its waits: 10 s" in said
    assert (tmp_path / "decision.json").read_text() == "its own"
    assert [json.loads(p.read_text())["word"] for p in tmp_path.glob("decision-*.json")] == ["GO ON"]


def test_the_table_says_where_a_trainer_waited_and_in_which_call(tool: Any) -> None:
    out = _run(tool, {"short-110": {"rebuild": (2, 1, 80.0)}}).word()
    assert [x.strip() for x in tool.table(out) if "waited" in x] == ["rebuild: waited 80.0 s in dxgvmb_send_sync_msg, asked 2 times for memory of the card and 1 times for pinned memory"]


@pytest.mark.parametrize(("where", "word"), [({}, "GO ON"), ({"short-110": {"rebuild": (1, 0, 0.0)}}, "FIND THE REQUEST"), ({"whole": {"last_batch": (1, 0, 0.0)}}, "FIND THE REQUEST")])
def test_players_at_rest_that_hold_a_request_up_leave_no_way_round(tool: Any, where: dict[str, dict[str, Any]], word: str) -> None:
    out = _run(tool, where, {"at_once": 20.5}).word()
    assert (out["players_at_rest"], out["word"]) == ("HELD UP", word)
    assert _run(tool, where, {"at_once": 19.5}).word()["players_at_rest"] == "LET THROUGH"


@pytest.mark.parametrize("answered", [0.1, 40.0])
def test_a_rest_that_was_none_answers_nothing(tool: Any, answered: float) -> None:
    """Neither when the requests come back nor when they wait: a player that has not said that it rests may still compute."""
    assert _run(tool, None, {"all_": False, "at_once": answered}).word()["word"] == "GO ON"  # for which nobody needs it
    out = _run(tool, {"whole": {"last_batch": (1, 0, 0.0)}}, {"all_": False, "at_once": answered}).word()
    assert (out["word"], out["players_at_rest"]) == ("UNREAD", "NOT READ")


def test_what_is_missing_gives_no_word(tool: Any) -> None:
    made = Made(tool)
    for name in ("short-490", *SHORT):
        made.learns(name)
    out = made.word(why="signal 15")
    assert (out["word"], out["notes"]) == ("UNREAD", ["signal 15"])
    made = Made(tool)
    for name in ("short-490", *SHORT[1:], "whole"):
        made.learns(name)
    made.asks("beside", 0.1, 0.1)
    made.rests()
    out = made.word()
    assert (out["word"], out["notes"]) == ("UNREAD", ["not learned: short-015"])
    idle = _run(tool, {"short-300": {"work": 0.1}}).word()
    assert idle["word"] == "UNREAD"
    assert "not at work beside short-300" in " ".join(idle["notes"])
    deaf = _run(tool, counted=0).word()
    assert (deaf["word"], deaf["notes"]) == ("UNREAD", ["torch's counts did not rise by one with each request on purpose"])
    killed = _run(tool).word(killed=True)
    assert (killed["word"], killed["notes"]) == ("UNREAD", ["the conductor did not write its end"])  # and with it what it saw of the waits
    assert _run(tool).word(net="another")["word"] == "OTHER NET"
    assert Made(tool).word(why="the GPU gate: 8")["word"] == "UNREAD"


@pytest.mark.parametrize(("after", "rest"), [(6.0, "LET THROUGH"), (24.0, "HELD UP")])
def test_a_request_from_the_play_that_is_answered_in_the_rest(tool: Any, after: float, rest: str) -> None:
    """How long it stood beside players at work says nothing about players at rest."""
    made = Made(tool)
    for name in ("short-490", *SHORT, "whole"):
        made.learns(name)
    made.says("asks", at="begins", kind="pinned", mib=64, when="beside")
    made.t += 40
    made.says("rest", at="begins", all=True)
    made.t += after
    made.says("asks", at="ends", kind="pinned", mib=64, when="beside", s=40 + after, new=1)
    made.asks("at rest", 0.1, 0.1)
    made.asks("later", 0.1, 0.1)
    made.t += 60
    made.says("rest", at="ends")
    out = made.word()
    assert (out["word"], out["players_at_rest"], out["at_rest"][0]) == ("GO ON", rest, after)


@pytest.mark.parametrize(("last", "answered", "rest", "word"), [
    (12.0, True, "LET THROUGH", "GO ON, REPAIR THE END"),
    (12.0, False, "NOT READ", "UNREAD"),  # the minute was over too early to know
    (24.0, False, "HELD UP", "FIND THE REQUEST"),
    (-5.0, True, "NOT READ", "UNREAD"),  # it was made after the minute, when the players were ended, and took 40 s
])
def test_only_what_happens_in_the_minute_says_what_players_at_rest_do(tool: Any, last: float, answered: bool, rest: str, word: str) -> None:
    """``last``: for how long the last request had stood when the minute was over."""
    made = Made(tool)
    made.learns("short-490")
    for name in SHORT:
        made.learns(name)
    made.learns("whole", last_batch=(1, 0, 0.0))
    made.asks("beside", 0.1, 0.1)
    made.says("rest", at="begins", all=True)
    made.asks("at rest", 16.0, 16.0)
    made.asks("later", 0.1)
    begun = made.t
    made.says("asks", at="begins", kind="card", mib=1536, when="later")
    made.t = begun + max(last, 0.0)
    if answered and last > 0:
        made.says("asks", at="ends", kind="card", mib=1536, when="later", s=last, new=1)
    made.says("rest", at="ends")
    if last < 0:
        made.rows[-2]["t"] = begun + 5.0
        made.t = begun + 45.0
        made.says("asks", at="ends", kind="card", mib=1536, when="later", s=40.0, new=1)
    out = made.word()
    assert (out["players_at_rest"], out["word"]) == (rest, word)


@pytest.mark.parametrize(("rest", "all_", "word"), [(4.0, True, "FIRST UPDATE ONLY"), (60.0, True, "FIND THE REQUEST"), (60.0, False, "UNREAD")])
def test_a_request_that_only_players_at_rest_let_through(tool: Any, rest: float, all_: bool, word: str) -> None:
    """It has stood for a minute, and the test lets the players rest. If that does not help either, nothing after it is learned. If a player never says that it rests, nothing is known."""
    made = Made(tool)
    made.learns("short-490")
    made.learns("short-015", rebuild=(1, 0, 60.0 + rest), never_ends=rest > 20)
    end = made.t
    made.t = end - rest
    made.says("break", at="begins")
    if all_:
        made.says("break", at="all rest")
    made.t = end
    made.says("break", at="ends")
    if rest < 20:
        for name in (*SHORT[1:], "whole"):
            made.learns(name)
        made.asks("beside", 0.1, 0.1)
        made.rests()
    out = made.word(why=None if rest < 20 else "a request was not answered beside players at rest either")
    assert (out["word"], out["breaks"], out["at_rest"][:1]) == (word, 1, [rest] * all_)
