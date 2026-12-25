"""scripts/sealed_answers.py on a tiny real collect, laid out as a link of a long line: silent when all is well, loud for the faults it is for, and
without a trace in the run."""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterator
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine.moves.encode import FULL_TO_COMPACT_POLICY, move_to_index
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import CollectSettings, collect_generation
from scripts import sealed_answers as sa
from tests.simple_rl_helpers import QuietStockfish, save_tiny_checkpoint

RUN = "LM-01-20261224"
SMALL = sa.Size(games=6, rows=6, leaves=8, least_roots=20, least_leaves=60)
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | "


def _net(path: Path, seed: int) -> Path:
    """A tiny net whose answers differ from move to move and from net to net."""
    held = torch.load(save_tiny_checkpoint(path, seed=seed), map_location="cpu", weights_only=False)
    draw = torch.Generator().manual_seed(seed)
    for w in held["model"].values():
        if w.is_floating_point():
            w.add_(0.15 * torch.randn(w.shape, generator=draw))
    torch.save(held, path)
    return path


@pytest.fixture(scope="module")
def links(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("sealed_answers")
    loop = tmp / "links" / RUN / "A/loop"
    openings = tmp / "train.jsonl"
    openings.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": START + m}) + "\n"
                                for i, m in enumerate(("e2e4 e7e5", "d2d4 d7d5 c2c4", "g1f3", "c2c4 g8f6"))))
    settings = CollectSettings(games=8, concurrency=8, sims=24, topk=16, max_plies=24, seed=9, book_mix=(1.0,), repetition_draw="in_tree_twofold")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect_mod, "_open_stockfish", lambda _s: QuietStockfish([0.0, 1.0, 0.0]))
        collect_generation(gen_dir=loop / "gen_0001/collect", generation=1, checkpoint=_net(tmp / "net.pt", 5), train_jsonl=openings, settings=settings)
    (loop / "gen_0001/phase.json").write_text("{}")
    (loop / "gen_0000").mkdir()
    (loop / "gen_0000/phase.json").write_text("{}")  # the lineage's copy: not of this link's making
    (loop.parents[1] / "start.json").write_text(json.dumps({"lines": ["A"], "bases": {"A": 0}}))
    return tmp / "links"


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """The conditions of a real start, without lowering the priority of the test run for good."""
    nice: list[int] = []
    monkeypatch.setattr(os, "nice", nice.append)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sa, "look_at", partial(sa.look_at, size=SMALL))
    threads = torch.get_num_threads()
    yield nice
    torch.set_num_threads(threads)


def _call(links: Path, books: Path, *more: str) -> int:
    return sa.main(["--links", str(links), "--name", "LM", "--books", str(books), "--threads", "1", *more])


def _collect(links: Path) -> Path:
    return links / RUN / "A/loop/gen_0001/collect"


def _book(books: Path, g: int = 1) -> dict[str, Any]:
    return json.loads((books / RUN / f"A-{g}.json").read_text())


def _tree(root: Path) -> dict[str, tuple[int, int, str]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "")
            for p in root.rglob("*")}


# ---------------------------------------------------------------- what it finds

def test_a_good_generation_is_passed_in_silence_and_the_run_is_left_as_it_was(
        links: Path, tmp_path: Path, cpu: list[int], capfd: pytest.CaptureFixture[str]) -> None:
    before = _tree(links)
    assert _call(links, tmp_path) == sa.GOOD
    assert capfd.readouterr() == ("", "")
    assert _tree(links) == before
    assert cpu == [19]
    book = _book(tmp_path)
    assert (book["word"], book["form"], book["faults"]) == ("GOOD", "module", [])
    assert book["roots"] >= 20
    assert book["leaves"] >= 100
    for k in ("root_prior", "root_value", "leaf_value"):  # the same arithmetic on the same machine
        assert book[k]["max"] < 1e-3, k


def _stale_net(links: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The games were played by another net than the one that the manifest names."""
    del links
    other, real = _net(tmp_path / "other.pt", 6), sa.settled

    def named(path: Path) -> Any:
        x = real(path)
        if path.name == "manifest.json":
            x["inputs"]["checkpoint"] = {"path": str(other), "sha256": sa.sha(other)}
        return x
    monkeypatch.setattr(sa, "settled", named)


def _change(monkeypatch: pytest.MonkeyPatch, change: Any) -> None:
    """``change`` is made to what every shard gives of the search."""
    real = sa.stored

    def changed(arrs: dict[str, Any], rows: np.ndarray) -> dict[str, np.ndarray]:
        out = real(arrs, rows)
        change(out)
        return out
    monkeypatch.setattr(sa, "stored", changed)


def test_games_of_another_net_are_a_fault(links: Path, tmp_path: Path, cpu: list[int], monkeypatch: pytest.MonkeyPatch,
                                          capfd: pytest.CaptureFixture[str]) -> None:
    del cpu
    _stale_net(links, tmp_path, monkeypatch)
    capfd.readouterr()  # the trainer that makes the net talks
    assert _call(links, tmp_path / "books") == sa.FAULT
    out, err = capfd.readouterr()
    assert out == ""
    assert f"{RUN} A-1: FAULT: " in err
    for k in ("root_prior", "root_value", "leaf_value"):
        assert f"the mean distance of {k} is" in err
    assert _book(tmp_path / "books")["word"] == "FAULT"


@pytest.mark.parametrize("wrong", [0.0, math.nan])
def test_one_wrong_leaf_answer_is_a_fault(links: Path, monkeypatch: pytest.MonkeyPatch, wrong: float) -> None:
    """The search turns an answer that is not a number into a draw. Of all the leaves of the sample one is made so."""
    done: list[float] = []

    def change(a: dict[str, np.ndarray]) -> None:
        q = a["root_child_q"]
        # the search's own answer there is far from a draw
        at = max(zip(*np.nonzero(a["root_child_visits"] == 1), strict=True), key=lambda at: abs(float(q[at])))
        done.append(abs(float(q[at])))
        q[at] = wrong
    _change(monkeypatch, change)
    found = sa.look_at(_collect(links), sa.Size(games=99, rows=999, leaves=999, least_roots=1, least_leaves=1))
    (answer,) = done
    assert answer > sa.LIMITS["module"].value_one
    ((name, far, _),) = found["far_off"]
    assert name == "leaf_value"
    assert far == pytest.approx(answer, abs=1e-3) or math.isnan(wrong)
    assert any(x.startswith("single answers too far off: 1, the worst leaf_value by ") for x in found["faults"])


def _form(monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    """The collect says that it ran this form."""
    real = sa.settled
    monkeypatch.setattr(sa, "settled", lambda p: {**real(p), "forward_form_realised": form} if p.name == "stats.json" else real(p))


def test_the_compiled_forward_is_held_to_its_own_limits(links: Path, tmp_path: Path, cpu: list[int], monkeypatch: pytest.MonkeyPatch,
                                                        capfd: pytest.CaptureFixture[str]) -> None:
    """The running line's form, from its stats.json to the word. One answer is off by more than it may be, and by less than today's forward may."""
    del cpu
    assert _call(links, tmp_path / "todays") == sa.GOOD
    with monkeypatch.context() as mp:
        _form(mp, "lean16_compiled")
        assert _call(links, tmp_path / "well") == sa.GOOD
    assert [_book(tmp_path / x)["limits"] for x in ("todays", "well")] == [asdict(sa.LIMITS["module"]), asdict(sa.LIMITS["lean16_compiled"])]
    assert capfd.readouterr() == ("", "")

    def change(a: dict[str, np.ndarray]) -> None:
        a["root_net_value"][0] += 0.08
    _change(monkeypatch, change)
    assert _call(links, tmp_path / "todays-off") == sa.GOOD
    _form(monkeypatch, "lean16_compiled")
    assert _call(links, tmp_path / "off") == sa.FAULT
    assert "single answers too far off: 1, the worst root_value by 0.080 at " in capfd.readouterr().err


def test_a_form_without_limits_is_no_pass(links: Path, tmp_path: Path, cpu: list[int], monkeypatch: pytest.MonkeyPatch,
                                          capfd: pytest.CaptureFixture[str]) -> None:
    del cpu
    _form(monkeypatch, "lean17")
    assert _call(links, tmp_path) == sa.UNKNOWN
    assert "NOT CHECKED: ValueError: no limits are known for the forward 'lean17'" in capfd.readouterr().err
    assert not (tmp_path / RUN).exists()


def test_a_wrong_prior_at_the_roots_is_a_fault(links: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The even prior that the search puts in the place of one that is not a number."""
    def change(a: dict[str, np.ndarray]) -> None:
        kept = a["root_child_visits"] >= 0
        a["root_log_prior"] = np.where(kept, -np.log(np.maximum(kept.sum(1, keepdims=True), 1)), -np.inf)
    _change(monkeypatch, change)
    found = sa.look_at(_collect(links), SMALL)
    assert [x for x in found["faults"] if "mean" in x] == [f"the mean distance of root_prior is {found['root_prior']['mean']:.4f}, allowed is 0.012"]


@pytest.mark.parametrize(("far", "said"), [
    (0.0029, None), (0.0031, "the mean distance of leaf_value is 0.0031, allowed is 0.003"), (math.nan, "the mean distance of leaf_value is nan")])
def test_the_mean_is_judged_by_the_form(far: float, said: str | None) -> None:
    d = {"leaf_value": np.full(4, far)}
    faults, _ = sa.judge(d, {"leaf_value": ["a"] * 4}, sa.LIMITS["lean16_compiled"])
    assert (said is None and not faults) or (said is not None and faults[0].startswith(said))
    assert math.isnan(far) or not sa.judge(d, {"leaf_value": ["a"] * 4}, sa.LIMITS["module"])[0]


def test_todays_forward_does_not_pass_for_the_compiled_one() -> None:
    """Distances that sealed games of today's forward gave (record of LM, amendment of 2026-12-24)."""
    far = {"root_prior": np.full(700, 0.0063), "root_value": np.full(700, 0.0037), "leaf_value": np.full(1900, 0.0037)}
    fens = {k: ["a"] * len(v) for k, v in far.items()}
    assert len(sa.judge(far, fens, sa.LIMITS["lean16_compiled"])[0]) == 3
    assert sa.judge(far, fens, sa.LIMITS["module"]) == ([], [])


# ---------------------------------------------------------------- which position the network was asked for

def _after(fen: str, move: str, rule: str = "in_tree_twofold", before: str = "") -> tuple[chess.Board, float] | None:
    b = chess.Board(fen)
    for u in before.split():
        b.push_uci(u)
    return sa.leaf_after(b, int(FULL_TO_COMPACT_POLICY[move_to_index(b.parse_uci(move), b)]), rule)


def test_the_leaf_after_a_move() -> None:
    plain = _after(chess.STARTING_FEN, "e2e4")
    assert plain is not None
    assert plain[1] == -1.0
    assert plain[0].fen().startswith("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b")

    # Ra1-a8+ leaves the king one square, h7: the search plays that before it asks, and the side to move is the root's again
    forced = _after("7k/6p1/8/2p5/8/2P5/1P4PP/R6K w - - 0 1", "a1a8")
    assert forced is not None
    assert forced[1] == 1.0
    assert forced[0].move_stack[-1].uci() == "h8h7"


def test_what_a_rule_or_the_tablebases_answer_is_left_out() -> None:
    assert _after("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8") is None  # mate
    assert _after("6k1/5ppp/8/8/8/8/6PP/R5K1 w - - 0 1", "a1a7") is not None
    assert _after("6k1/5ppp/8/8/8/8/R7/6K1 w - - 0 1", "a2a7") is None  # six men
    back = "g1f3 g8f6 f3g1"
    assert _after(chess.STARTING_FEN, "f6g8", "any_twofold", back) is None  # drawn by the collect's rule
    assert _after(chess.STARTING_FEN, "f6g8", "in_tree_twofold", back) is not None  # the first time was before the root


# ---------------------------------------------------------------- when nothing is known

def test_too_small_a_sample_is_no_pass(links: Path, tmp_path: Path, cpu: list[int], monkeypatch: pytest.MonkeyPatch,
                                       capfd: pytest.CaptureFixture[str]) -> None:
    del cpu
    monkeypatch.setattr(sa, "look_at", partial(sa.look_at, size=sa.Size()))
    assert _call(links, tmp_path) == sa.UNKNOWN
    assert "NOT CHECKED: ValueError: only " in capfd.readouterr().err
    assert not (tmp_path / RUN).exists()  # so the next call looks again


def test_it_refuses_whatever_could_reach_the_card(links: Path, tmp_path: Path, cpu: list[int], monkeypatch: pytest.MonkeyPatch,
                                                  capfd: pytest.CaptureFixture[str]) -> None:
    del cpu
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert _call(links, tmp_path) == sa.UNKNOWN
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert _call(links, tmp_path) == sa.UNKNOWN
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    assert _call(links, tmp_path) == sa.UNKNOWN
    err = capfd.readouterr().err
    assert err.count("start me with CUDA_VISIBLE_DEVICES=") == 2
    assert err.count("start me with a CPU build") == 1


@pytest.mark.parametrize("books", [f"{RUN}/answers", ".", "beside"])
def test_it_writes_into_no_link(links: Path, tmp_path: Path, cpu: list[int], books: str) -> None:
    """Also not when B is the folder of the links itself, or leads there: B/<link> is the link then."""
    del cpu
    (tmp_path / "beside").symlink_to(links)
    before = _tree(links)
    with pytest.raises(SystemExit) as e:
        _call(links, tmp_path / books if books == "beside" else links / books)
    assert e.value.code == 2
    assert _tree(links) == before


def test_a_net_that_is_not_the_named_one_is_refused(links: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sa, "sha", lambda _p: "0" * 64)
    with pytest.raises(ValueError, match="not the one that the manifest names"):
        sa.look_at(_collect(links), SMALL)


# ---------------------------------------------------------------- when a look is due

@pytest.fixture
def line(tmp_path: Path) -> Path:
    """Two links without games: LM's first with generations up to 735, its second with one, and another table's link beside them."""
    for run, base, made in (("LM-01-20261224", 615, range(616, 736)), ("LM-02-20261225", 735, range(736, 737)), ("LN-01-20261230", 900, range(901, 902))):
        for g in (base, *made):
            (tmp_path / run / f"A/loop/gen_{g:04d}").mkdir(parents=True)
            (tmp_path / run / f"A/loop/gen_{g:04d}/phase.json").write_text("{}")
        (tmp_path / run / "start.json").write_text(json.dumps({"lines": ["A"], "bases": {"A": base}}))
    (tmp_path / "LM-02-20261225/A/loop/gen_0737").mkdir()  # being played
    return tmp_path


def _due(links: Path, books: Path) -> int | None:
    """The generation that the next call reads."""
    link = sa.newest(links, "LM")
    assert link is not None
    return link[2][-1] if sa.due(links, "LM", books, 24, *link) else None


def _seal(links: Path, *generations: int) -> None:
    for g in generations:
        d = links / f"LM-02-20261225/A/loop/gen_{g:04d}"
        d.mkdir(exist_ok=True)
        (d / "phase.json").write_text("{}")


def test_the_first_look_at_a_link_and_then_one_every_24(line: Path, tmp_path: Path) -> None:
    books = tmp_path / "books"
    (books / "LM-01-20261224").mkdir(parents=True)
    (books / "LM-01-20261224/A-735.json").write_text("{}")
    assert _due(line, books) == 736  # a new link has new programs
    (books / "LM-02-20261225").mkdir()
    (books / "LM-02-20261225/A-736.json").write_text("{}")
    assert _due(line, books) is None
    _seal(line, *range(737, 760))
    assert _due(line, books) is None
    _seal(line, 760, 761)
    assert _due(line, books) == 761


def test_a_named_generation_is_found_in_the_link_that_made_it(line: Path) -> None:
    """The look back for the first bad generation may lead into the link before."""
    found = {g: sa.newest(line, "LM", g) for g in (616, 735, 736, 615, 737, 901)}
    assert {g: x and x[0].name for g, x in found.items()} == {
        616: "LM-01-20261224", 735: "LM-01-20261224", 736: "LM-02-20261225",
        615: None, 737: None, 901: None}  # the parent's copy, the one being played, another table's


def test_a_link_without_a_generation_of_its_own_has_nothing_to_read(line: Path, tmp_path: Path) -> None:
    (line / "LM-02-20261225/A/loop/gen_0736/phase.json").unlink()
    assert _due(line, tmp_path / "books") is None


def test_a_name_without_a_link_is_not_met_with_silence(line: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        sa.main(["--links", str(line), "--name", "LX", "--books", str(tmp_path / "books")])
    assert e.value.code == 2
    assert "no claimed link of LX" in capfd.readouterr().err


@pytest.mark.parametrize("held", ["LM-HOLD", "CPU-QUIET"])
def test_no_look_while_the_machine_is_wanted_for_something_else(line: Path, tmp_path: Path, held: str) -> None:
    (line / held).touch()
    assert _due(line, tmp_path / "books") is None
    (line / held).unlink()
    assert _due(line, tmp_path / "books") == 736


def test_nothing_due_costs_nothing_and_says_nothing(links: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capfd: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sa, "look_at", lambda *_a, **_k: pytest.fail("a look that was not due"))
    (tmp_path / RUN).mkdir()
    (tmp_path / RUN / "A-1.json").write_text("{}")
    assert _call(links, tmp_path) == sa.GOOD
    assert capfd.readouterr() == ("", "")


def test_a_named_generation_is_read_at_once_and_told(links: Path, tmp_path: Path, cpu: list[int], capfd: pytest.CaptureFixture[str]) -> None:
    del cpu
    (tmp_path / RUN).mkdir()
    (tmp_path / RUN / "A-1.json").write_text("{}")
    assert _call(links, tmp_path, "--generation", "1") == sa.GOOD
    assert json.loads(capfd.readouterr().out)["word"] == "GOOD"
    with pytest.raises(SystemExit):
        _call(links, tmp_path, "--generation", "0")
