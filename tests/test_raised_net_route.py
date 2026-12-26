"""Run RM's tool and driver (docs/experiments/2026-12-25-route-match.md) in a made-up bank: small files in place of the nets, a file in place of the card, and a
player that writes what the match runner would leave. The tool runs as in the real bank, as programs of their own beside BN's and GR's bytes."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.test_catch_up_record import _load
from tests.test_catch_up_tool import PANEL, SEARCH, _book, _edit

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-25-route-match.md"
FILES = {"gr_tool": DOCS / "source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt", "bn_tool": DOCS / "source/2026-12-23-bigger-net-stage1/bn_tool.py.txt",
         "route": DOCS / "source/2026-12-25-route-match/route.py.txt"}
PAIRS = 20

#: In place of the match runner. mode.json beside it holds a list; every start takes its first word.
PLAYER = '''
import json, sys, time
from pathlib import Path
here = Path(__file__).parent
modes = json.loads((here / "mode.json").read_text()); mode = modes.pop(0); (here / "mode.json").write_text(json.dumps(modes))
cmd = json.loads(Path(sys.argv[1]).read_text())["command"]; flag = dict(zip(cmd, cmd[1:]))
if mode == "refused": sys.exit(8)
if mode == "fails": sys.exit("something is wrong")
if mode == "memory": sys.exit("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
hashes = json.loads((here / "hashes.json").read_text())
openings = [x.split("]")[-1].split() for x in Path(flag["--openings"]).read_text().split("\\n\\n") if x.strip() and not x.startswith("[")]
won = int(mode) if mode.isdigit() else 0          # so many games of two for each opening, from the first on
games, pgn = [], []
for pair, moves in enumerate(openings):
    for white in (True, False):
        win = 2 * pair + (not white) < won; result = "1-0" if win is white else "0-1"
        games.append({"kind": "game", "pair_id": pair, "a_is_white": white, "result": result, "score_candidate": float(win), "opening_uci": moves})
        names = (flag["--pgn-candidate-name"], flag["--pgn-reference-name"]); names = names if white else names[::-1]
        pgn += [f'[White "{names[0]}"]', f'[Black "{names[1]}"]', f'[Result "{result}"]']
with open(flag["--games-out"], "w") as f:
    for g in games[:5] if mode == "sits" else games: f.write(json.dumps(g) + "\\n")
if mode == "sits": time.sleep(600)
Path(flag["--pgn-out"]).write_text("\\n".join(pgn) + "\\n")
Path(flag["--out"]).write_text(json.dumps({
    "candidate_sha256": hashes[flag["--candidate"]], "reference_sha256": hashes[flag["--reference"]], "openings_sha256": hashes[flag["--openings"]], "truncated": False,
    "resumed_pairs": 0, "game_log_agrees": True, "games": len(games), "pairs": len(openings), "sims_candidate": int(flag["--sims"]), "sims_reference": int(flag["--sims"]),
    "seed": int(flag["--seed"]), "draw_rule": "threefold", "temperature": 0.1, "gumbel_add_noise": False, "search_candidate": hashes["search"], "search_reference": hashes["search"],
    "max_plies": 600, "max_plies_unresolved": 0, "score": won / len(games)}))
'''
#: In place of the project's gate: it refuses while the made-up card is open anywhere.
GATE = '''
import os, sys
card = os.path.join(os.path.dirname(os.path.abspath(__file__)), "card")
for p in filter(str.isdigit, os.listdir("/proc")):
    try:
        if any(os.readlink(f"/proc/{p}/fd/{f}") == card for f in os.listdir(f"/proc/{p}/fd")):
            print(f"REFUSED: a process holds the device: pid {p}", file=sys.stderr); sys.exit(8)
    except OSError: pass
'''


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in ("gr_tool", "bn_tool"):
        monkeypatch.setitem(sys.modules, name, _load(name, FILES[name]))
    return _load("route", FILES["route"])


class Bank:
    def __init__(self, root: Path, route: Any) -> None:
        self.route, self.ops, self.b = route, root / "ops", root / "ops/ROUTE-X"
        self.code, self.stand, self.run = root / "code", root / "stand", root / "ops/ROUTE-X/run"
        for d in (self.b / "scripts", self.b / "proofs", self.code / "scripts", self.stand, self.ops / "LONG-LINE-A"):
            d.mkdir(parents=True)
        for name, path in FILES.items():
            shutil.copyfile(path, self.b / f"scripts/{name}.py")
        (self.stand / "player.py").write_text(PLAYER)
        (self.stand / "gate.py").write_text(GATE)
        (self.stand / "card").write_text("")
        (self.b / "launch.sh").write_text("")
        (self.ops / "LONG-LINE-A/line.env").write_text("LINKS=$O; NAME=LX  # the line\nPACK_NAMES=LL,LM\n")
        (self.ops / "LONG-LINE-A/line.pid").write_text("1\n")
        (self.ops / "LX-HOLD").write_text("")
        (self.code / "scripts/check_c_extensions_fresh.py").write_text("")
        for c in (["init", "-q"], ["add", "."], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "x"]):
            subprocess.run(["git", *c], cwd=self.code, check=True)
        pin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.code, capture_output=True, text=True, check=True).stdout.strip()
        self.env: dict[str, object] = {"W": self.code, "PIN": pin, "PY": sys.executable, "CPU": sys.executable, "OPS": self.ops, "TB": "tb", "DEVICE": "cpu", "CARD": self.stand / "card",
                    "GATE": self.stand / "gate.py", "NEUTRAL": self.stand / "player.py", "SHORT": 50, "REHEARSAL": 1}
        self.pin_env()
        for net in ("raised", "line"):
            (root / f"{net}.pt").write_text(net)
        book = _book(root / "book.jsonl", 40)
        core = {**route.REGISTERED, "nets": {"ours_1": route.sha(root / "raised.pt"), "A-495": route.sha(root / "line.pt")}, "book": route.sha(book), "lines": [11, 10 + PAIRS],
                "match": {**route.REGISTERED["match"], "pairs": PAIRS}}
        (root / "core.json").write_text(json.dumps(core))
        (root / "panel.json").write_text(json.dumps(PANEL))
        self.plan_args = ["plan", "--inputs", self.b / "inputs", "--raised", root / "raised.pt", "--line", root / "line.pt", "--book", book, "--panel", root / "panel.json",
                          "--plan-core", root / "core.json"]
        assert self.tool(*self.plan_args).returncode == 0
        inputs = self.b / "inputs"
        (self.stand / "hashes.json").write_text(json.dumps({**{str(inputs / f): route.sha(inputs / f) for f in route.FILES}, "search": SEARCH}))
        self.seal()
        self.started: list[subprocess.Popen[bytes]] = []

    def pin_env(self, **more: object) -> None:
        self.env.update(more)
        (self.b / "pin.env").write_text("# names\n" + "".join(f"{k}={v}\n" for k, v in self.env.items()))

    def seal(self) -> None:
        subprocess.run("sha256sum launch.sh pin.env scripts/* inputs/* > SHA256SUMS", shell=True, cwd=self.b, check=True)

    def tool(self, *argv: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-IB", str(self.b / "scripts/route.py"), *map(str, argv)], capture_output=True, text=True, check=False)

    def modes(self, *modes: object) -> None:
        (self.stand / "mode.json").write_text(json.dumps([str(m) for m in modes]))

    def drive(self) -> subprocess.Popen[bytes]:
        """The driver as launch.sh starts it, with the program that writes the last lines."""
        self.run.mkdir(exist_ok=True)
        argv = [sys.executable, "-IBu", str(self.b / "scripts/route.py")]
        with (self.b / "run.log").open("a") as log:
            driver = subprocess.Popen([*argv, "run", "--bank", str(self.b)], stdout=log, stderr=log, start_new_session=True)
            last = subprocess.Popen([*argv, "ended", "--bank", str(self.b), "--pid", str(driver.pid)], stdout=log, stderr=log, start_new_session=True)
        self.started += [driver, last]
        return driver

    def other_job(self, hidden: bool = False) -> subprocess.Popen[bytes]:
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        job = subprocess.Popen(["sh", "-c", 'exec 3< "$0"; echo ready; exec sleep 600', str(self.stand / "card")], stdout=subprocess.PIPE,
                               env={**env, "CUDA_VISIBLE_DEVICES": ""} if hidden else env)
        assert job.stdout is not None
        job.stdout.readline()
        self.started.append(job)
        return job

    def log(self) -> str:
        return (self.b / "run.log").read_text()

    def folders(self) -> list[str]:
        return sorted(p.name for p in (self.run / "tries").glob("*"))

    def players(self) -> list[int]:
        found = []
        for p in filter(str.isdigit, os.listdir("/proc")):
            try:
                if str(self.stand / "player.py").encode() in Path(f"/proc/{p}/cmdline").read_bytes():
                    found.append(int(p))
            except OSError:
                continue
        return found

    def until(self, what: Callable[[], object], seconds: float = 60) -> None:
        end = time.monotonic() + seconds
        while not what():
            assert time.monotonic() < end, self.log()
            time.sleep(0.05)

    def ends(self, driver: subprocess.Popen[bytes], count: int = 1) -> str:
        """The driver's word, by the line that night scripts look for. Unless it was killed outright, the line stands there as soon as the driver is gone."""
        if driver.wait(60) != -signal.SIGKILL:
            assert self.log().count("THE DRIVER HAS ENDED") == count, self.log()
        self.until(lambda: self.log().count("THE DRIVER HAS ENDED") == count)
        self.started[self.started.index(driver) + 1].wait(60)
        assert self.log().count("THE DRIVER HAS ENDED") == count
        return [x for x in self.log().splitlines() if "THE DRIVER HAS ENDED" in x][-1].partition("The word: ")[2]

    def decision(self) -> dict[str, Any]:
        return json.loads((self.run / "decision.json").read_text())


@pytest.fixture
def bank(tmp_path: Path, route: Any) -> Iterator[Bank]:
    b = Bank(tmp_path, route)
    yield b
    for p in b.started:
        if p.poll() is None:
            p.kill()
        p.wait()


# ---------------------------------------------------------------- the plan, the command, the words

def test_plan_takes_the_registered_lines_and_nets(bank: Bank, tmp_path: Path) -> None:
    lines = [json.loads(x)["line"].split("|")[1].split() for x in (tmp_path / "book.jsonl").read_text().splitlines()]
    import chess.pgn
    with (bank.b / "inputs/openings.pgn").open() as f:
        got = [[m.uci() for m in g.mainline_moves()] for g in iter(lambda: chess.pgn.read_game(f), None)]
    assert got == lines[10:30]
    assert "written once" in bank.tool(*bank.plan_args).stderr
    (tmp_path / "raised.pt").write_text("another net")
    shutil.rmtree(bank.b / "inputs")
    assert "is not ours_1" in bank.tool(*bank.plan_args).stderr
    with (tmp_path / "book.jsonl").open("a") as f:
        f.write("\n")
    assert "not the registered one" in bank.tool(*bank.plan_args).stderr


def test_command_is_bns_with_other_nets_openings_and_seed(route: Any, bank: Bank) -> None:
    plan, inputs = route.load(bank.b / "inputs"), bank.b / "inputs"
    ours = route.command(plan, inputs, Path("pin"), Path("d"), "cuda", "tb")
    theirs = route.bn.match_command(route.bn.REGISTERED, inputs, Path("pin"), Path("d"), {"large": inputs / "ours_1.pt", "small": inputs / "A-495.pt"}, "cuda", "tb")
    assert {a for a, x, y in zip(ours, ours[1:], theirs[1:], strict=False) if x != y} == {"--games", "--seed", "--pgn-candidate-name", "--pgn-reference-name", "--label"}
    assert route.REGISTERED["match"] == {**route.bn.REGISTERED["match"], "seed": route.REGISTERED["match"]["seed"]} != route.bn.REGISTERED["match"]
    assert bank.tool("settings", "--inputs", inputs, "--pin", "pin", "--syzygy", "tb").returncode == 0
    assert bank.tool("settings", "--inputs", inputs, "--pin", "pin", "--syzygy", "other").returncode == 1


def test_words_change_at_the_registered_limits(route: Any) -> None:
    plan = route.REGISTERED
    words = [route.word_of(route.score_at(d), plan) for d in (900, 0, -124.9, -125.0, -125.1, -199.9, -200.0, -200.1, -900)]
    assert words == ["NEAR ENOUGH"] * 4 + ["LONGER"] * 3 + ["ROUTE TOO SHORT"] * 2
    assert [route.word_of(x, plan) for x in (0.0, 1.0)] == ["ROUTE TOO SHORT", "NEAR ENOUGH"]
    assert route.score_at(-125.0) == pytest.approx(0.3275, abs=1e-4)
    assert route.bn.elo(route.score_at(-200.0)) == pytest.approx(-200.0)


# ---------------------------------------------------------------- the driver

@pytest.mark.parametrize(("won", "word"), [(18, "NEAR ENOUGH"), (12, "LONGER"), (8, "ROUTE TOO SHORT"), (0, "ROUTE TOO SHORT")])
def test_a_match_is_played_and_read(bank: Bank, won: int, word: str) -> None:
    bank.modes(won)
    said = bank.ends(bank.drive())
    got = bank.decision()
    assert (got["word"], got["problems"], got["match"]["score"], got["match"]["pairs"], got["begun_anew"]) == (word, [], won / 40, PAIRS, [])
    assert said.startswith(f"{word}: ours_1 minus A-495 ")
    assert "not the registered plan" in said
    assert bank.folders() == ["try_01"]


def test_a_try_beside_another_job_is_laid_aside_and_played_again_whole(bank: Bank) -> None:
    bank.modes("sits", "sits", "memory", 18)
    job = bank.other_job()
    driver = bank.drive()
    bank.until(lambda: "waiting for the card" in bank.log())
    assert not bank.folders()
    for n in (1, 2):                                            # more often than the registered number of failures
        job.kill()
        job.wait()
        bank.until(lambda n=n: (bank.run / f"tries/try_{n:02d}/games.jsonl").exists())
        job = bank.other_job()
        time.sleep(0.5)                                         # the driver has looked
        for p in bank.players():
            os.kill(p, signal.SIGKILL)
        bank.until(lambda n=n: f"aside_{n:02d}" in bank.folders())
    job.kill()
    job.wait()
    said = bank.ends(driver)
    got = bank.decision()
    assert said.startswith("NEAR ENOUGH")
    assert got["match"]["score"] == 18 / 40
    assert [re.sub(r" \(.*", "", x) for x in got["begun_anew"]] == ["beside another job on the card"] * 2 + ["the card's memory ran out, so another job was on it"]
    assert bank.folders() == ["aside_01", "aside_02", "aside_03", "try_04"]
    commands = [json.loads((bank.run / f"tries/{f}/command.json").read_text())["command"] for f in bank.folders()]
    assert len({tuple(x for x in c if "/tries/" not in x) for c in commands}) == 1


def test_two_failures_of_its_own_end_unread(bank: Bank) -> None:
    bank.modes("fails", "refused", "fails", 40)
    said = bank.ends(bank.drive())
    assert said == "UNREAD: 2 tries failed by themselves"
    assert bank.decision()["word"] == "UNREAD"
    assert bank.folders() == ["refused_02", "try_01", "try_03"]
    assert "it has its word" in bank.tool("check", "--bank", bank.b).stdout


def test_a_job_that_hides_the_card_excuses_nothing(bank: Bank) -> None:
    bank.modes("sits", "fails")
    driver = bank.drive()
    bank.until((bank.run / "tries/try_01/games.jsonl").exists)
    job = bank.other_job(hidden=True)
    time.sleep(0.5)
    for p in bank.players():
        os.kill(p, signal.SIGKILL)
    bank.until((bank.run / "tries/try_01/failed.json").exists)
    job.kill()
    assert bank.ends(driver).startswith("UNREAD")


@pytest.mark.parametrize("which", ["the runner", "all but the driver"])
def test_a_player_ended_from_outside_does_not_count(bank: Bank, which: str) -> None:
    bank.modes("sits", "sits", 18)
    driver = bank.drive()
    for n in (1, 2):
        bank.until((bank.run / f"tries/try_{n:02d}/games.jsonl").exists)
        for p in bank.players() if which != "the runner" else [p for p in bank.players() if b"--neutral" not in Path(f"/proc/{p}/cmdline").read_bytes()]:
            os.kill(p, signal.SIGTERM)
        bank.until(lambda n=n: f"aside_{n:02d}" in bank.folders())
    assert bank.ends(driver).startswith("NEAR ENOUGH")
    assert bank.decision()["begun_anew"] == ["the player alone was ended from outside"] * 2


def test_a_try_has_a_time_limit(bank: Bank) -> None:
    bank.pin_env(WALL=0.5)
    bank.modes("sits", "sits")
    assert bank.ends(bank.drive()).startswith("UNREAD")
    assert not bank.players()


@pytest.mark.parametrize("how", ["TERM to the group", "KILL to the driver", "HOLD", "the line is not held any more"])
def test_a_stop_ends_everything_and_the_same_start_goes_on(bank: Bank, how: str) -> None:
    bank.modes("sits", 4)
    driver = bank.drive()
    bank.until((bank.run / "tries/try_01/games.jsonl").exists)
    if how == "TERM to the group":
        os.killpg(driver.pid, signal.SIGTERM)
    elif how == "KILL to the driver":
        driver.kill()
    elif how == "HOLD":
        (bank.b / "HOLD").write_text("")
    else:
        (bank.ops / "LX-HOLD").unlink()
    assert bank.ends(driver).startswith("none, it was stopped")
    assert not bank.players()
    assert not (bank.run / "decision.json").exists()
    (bank.b / "HOLD").unlink(missing_ok=True)
    (bank.ops / "LX-HOLD").write_text("")
    assert bank.ends(bank.drive(), 2).startswith("ROUTE TOO SHORT")
    assert bank.folders() == ["aside_01", "try_02"]
    assert len(bank.decision()["begun_anew"]) == 1


# ---------------------------------------------------------------- the reading's checks

def _result(change: Callable[[Any], object]) -> Callable[[Path], None]:
    return lambda d: _edit(d / "match.jsonl", change)


FAULTS: dict[str, tuple[Callable[[Path], object], str]] = {
    "a net": (_result(lambda r: r.update(candidate_sha256=r["reference_sha256"])), "match: nets"),
    "the seats": (_result(lambda r: r.update(candidate_sha256=r["reference_sha256"], reference_sha256=r["candidate_sha256"])), "match: nets"),
    "openings": (_result(lambda r: r.update(openings_sha256="0")), "match: openings"),
    "the seed": (_result(lambda r: r.update(seed=1)), "match: seed"),
    "one side's search": (_result(lambda r: r.update(search_reference={**r["search_reference"], "gumbel": {"c_scale": 0.1}})), "match: search_reference"),
    "the searches": (_result(lambda r: r.update(sims_reference=128)), "match: searches"),
    "a resumed match": (_result(lambda r: r.update(resumed_pairs=3)), "match: whole"),
    "the score": (_result(lambda r: r.update(score=0.9)), "match: score"),
    "a lost game": (lambda d: (d / "games.jsonl").write_text("".join((d / "games.jsonl").read_text().splitlines(keepends=True)[:-1])), "match: pairs"),
    "the names in the PGN": (lambda d: (d / "match.pgn").write_text((d / "match.pgn").read_text().replace('White "ours_1"', 'White "A-495"', 1)), "match: PGN"),
    "half a file": (lambda d: (d / "match.jsonl").write_text("{"), "cannot be read"),
    "a second result": (lambda d: shutil.copytree(d, d.with_name("try_02")), "2 tries have a result"),
}


def test_every_planted_fault_makes_it_unread(bank: Bank) -> None:
    bank.modes(18)
    bank.ends(bank.drive())
    keep, out = bank.b / "keep", bank.b / "again.json"
    shutil.copytree(bank.run, keep)
    args = ("read", "--inputs", bank.b / "inputs", "--run", bank.run, "--out", out)
    assert bank.tool(*args).stdout.startswith("NEAR ENOUGH")
    assert json.loads(out.read_text()) == bank.decision()
    for name, (plant, problem) in FAULTS.items():
        plant(bank.run / "tries/try_01")
        assert bank.tool(*args).stdout.startswith("UNREAD"), name
        assert problem in "; ".join(json.loads(out.read_text())["problems"]), name
        shutil.rmtree(bank.run)
        shutil.copytree(keep, bank.run)


# ---------------------------------------------------------------- may it start?

def test_check_names_what_stands_against_a_start(bank: Bank) -> None:
    def said(code: int, text: str = "") -> None:
        got = bank.tool("check", "--bank", bank.b)
        assert (got.returncode, text in got.stdout) == (code, True), got.stdout + got.stderr

    said(0)
    (bank.b / "HOLD").write_text("")
    said(3, "NOT YET: HOLD lies in")
    (bank.b / "HOLD").unlink()
    (bank.ops / "LX-HOLD").unlink()
    said(3, "NOT YET: the long line LX is not held")
    (bank.ops / "LX-REVOKED").write_text("")                    # another line has taken over
    said(0)
    (bank.ops / "LONG-LINE-B").mkdir()
    (bank.ops / "LONG-LINE-B/line.env").write_text("NAME=LY\n")
    said(0)                                                     # it is prepared and has not begun
    (bank.ops / "LONG-LINE-B/line.pid").write_text("1\n")
    said(3, "NOT YET: the long line LY is not held")
    (bank.ops / "LY-HOLD").write_text("")
    (bank.ops / "CPU-QUIET").write_text("SOME-TEST")
    said(3, "NOT YET: another test has asked for a quiet machine: SOME-TEST")
    (bank.ops / "CPU-QUIET").write_text("SOME-TEST ROUTE-X night.sh")
    said(0)
    (bank.ops / "OTHER").mkdir()
    with (bank.ops / "OTHER/run.lock").open("w"):
        said(3, "uses OTHER/run.lock")
    (bank.ops / "SB-job").mkdir()
    with (bank.ops / "SB-job/heavy.lock").open("w"), (bank.ops / "LONG-LINE-B/line.lock").open("w"), (bank.b / "run.lock").open("w"):
        said(0)
    (bank.code / "new.py").write_text("")
    said(1, "WRONG: ")
    (bank.code / "new.py").unlink()
    (bank.b / "launch.sh").write_text("#")
    said(1, "WRONG: not the sealed files: launch.sh")
    del bank.env["REHEARSAL"]
    bank.pin_env()
    bank.seal()
    said(1, "WRONG: inputs/plan.json is not the registered plan")
    said(1, "WRONG: no passed rehearsal")
    proof = "".join(f"{bank.route.sha(p)}  {p.name}\n" for p in (bank.b / "launch.sh", *(bank.b / "scripts").iterdir()))
    (bank.b / "proofs/rehearsal.txt").write_text(proof + "THE REHEARSAL IS THROUGH\n")
    assert "rehearsal" not in bank.tool("check", "--bank", bank.b).stdout
    (bank.b / "proofs/rehearsal.txt").write_text(proof)
    said(1, "WRONG: no passed rehearsal")
    said(1, "NOT YET: the record with exactly this route.py is not on main")
    merged = bank.code / bank.route.ON_MAIN.partition(":")[2]
    merged.parent.mkdir(parents=True)
    shutil.copyfile(bank.b / "scripts/route.py", merged)
    for c in (["add", "."], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "x"], ["update-ref", "refs/remotes/origin/main", "HEAD"], ["reset", "-q", "--hard", "HEAD~"]):
        subprocess.run(["git", *c], cwd=bank.code, check=True)
    assert "not on main" not in bank.tool("check", "--bank", bank.b).stdout


# ---------------------------------------------------------------- the record

def test_record_has_the_registered_values(route: Any) -> None:
    text, r = RECORD.read_text(), route.REGISTERED
    for word in (*r["nets"].values(), r["book"], str(r["match"]["seed"]), "2,001 to 2,400", "−125", "−200", "NEAR ENOUGH", "LONGER", "ROUTE TOO SHORT", "UNREAD",
                 "route.py read --inputs I --run R --out R/decision.json"):
        assert word in text, word
    assert RECORD.name in (DOCS / "README.md").read_text()
