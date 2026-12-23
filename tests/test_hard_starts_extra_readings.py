"""Run HS's two extra readings (the addendum of docs/experiments/2026-12-22-hard-starts-replay.md): when S - O and P - O are given,
what each combination with the registered word means, and the loss of the searched move."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_hard_starts_replay_record import GAIN, MISTAKES, RECORDS, SEEDS, SLUG, WINDOWS, Run, _edit, _load, tool

__all__ = ["tool"]  # the fixture
SOURCE = RECORDS / "source" / SLUG
POINT = 0.010


@pytest.fixture
def extra(tool: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    module = _load("hs_extra", SOURCE / "hs_extra.py.txt")
    assert hashlib.sha256((SOURCE / "hs_tool.py.txt").read_bytes()).hexdigest() == module.HS_SHA256
    monkeypatch.setitem(sys.modules, "hs_tool", tool)
    return module


def _seal(bank: Path, groups: str) -> None:
    """What a real run writes and the registered reader does not open: who a run is, its rows, its nets, and a scorer check a run."""
    for group in groups:
        (bank / "mixed" / group).mkdir(parents=True)
        (bank / "mixed" / group / "sources.json").write_text(json.dumps([group]))
        for r in SEEDS:
            _edit(bank / "run" / f"{group}_{r}" / "arm.json", lambda m, arm=f"{group}_{r}", of=group: m.update(
                arm=arm, sources_sha256=hashlib.sha256((bank / "mixed" / of / "sources.json").read_bytes()).hexdigest()))
            for window in (4, 8, 12):
                net = f"{group}{r}{window}"
                _edit(bank / "run" / f"{group}_{r}" / "run" / f"gen_{window:04d}" / "train" / "manifest.json",
                      lambda m, sha=net: m.update(outputs={"model_avg": {"sha256": sha}}))
                _change(bank / "run" / "scores" / f"{group}_{r}_w{window:02d}.npz", net_sha256=np.asarray(net))
    (bank / "run" / "scores" / "checks.json").write_text(json.dumps({f"{group}_{r}_w12": {
        "policy_ce": 1.2, "loop_policy_ce": 1.2, "value_nll": 0.8, "loop_value_nll": 0.8} for group in groups for r in SEEDS}))


def _change(path: Path, **arrays: np.ndarray) -> None:
    with np.load(path) as z:
        every: dict[str, Any] = {k: z[k] for k in z.files}
    every.update(arrays)
    np.savez(path, **every)


class Both:
    """Run HS's bank, read, and the side bank with the five O runs."""

    def __init__(self, extra: Any, tool: Any, root: Path, o_gain: float) -> None:
        self.extra, self.tool, self.hs, self.bank = extra, tool, root / "hs", root / "extra"
        self.main = Run(tool, self.hs, GAIN)
        _seal(self.hs, "SP")
        self.main.read()
        self.own = Run(tool, self.bank, {f"P_{r}": o_gain for r in SEEDS})
        for r in SEEDS:
            (self.bank / "run" / f"P_{r}").rename(self.bank / "run" / f"O_{r}")
            for window in tool.REGISTERED["score_windows"]:
                (self.own.scores / f"P_{r}_w{window:02d}.npz").rename(self.own.scores / f"O_{r}_w{window:02d}.npz")
        _seal(self.bank, "O")

    def read(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        for name in ("chosen_moves", "searched"):
            monkeypatch.setattr(self.extra, name, lambda *_: {})
        monkeypatch.setattr(self.extra, "match_mistakes", lambda *given: {"word": given[-1]})
        self.extra.cmd_read(self.extra.argparse.Namespace(hs=str(self.hs), bank=str(self.bank)))
        return json.loads((self.bank / "run" / "extra.json").read_text())


def test_s_minus_o_and_p_minus_o_leave_the_registered_word_alone(extra: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = Both(extra, tool, tmp_path, 0.012)
    before = (both.hs / "run" / "decision.json").read_bytes()
    got = both.read(monkeypatch)
    group = got["group_O"]
    assert (group["problems"], got["registered_plan"], got["registered_word"]) == ([], True, "CARRIES OVER")
    assert group["by_window"]["S - O"]["12"]["margin"]["difference"] == pytest.approx(0.030 - 0.012, abs=1e-9)
    assert group["by_window"]["P - O"]["12"]["margin"]["difference"] == pytest.approx(-0.012, abs=1e-9)
    assert (group["S - O"]["clearly_above_zero"], group["P - O"]["clearly_above_zero"]) == (True, False)
    assert "is recommended" in group["meaning"][0]
    assert "partly P's loss" in group["meaning"][1]
    assert (both.hs / "run" / "decision.json").read_bytes() == before


def _other_order(both: Both) -> None:
    train = both.bank / "run" / "O_3" / "run" / "gen_0005" / "train"
    np.savez(train / "presented.npz", gen=np.full(30, 5), row=np.arange(30))


def _other_updates(both: Both) -> None:
    for window in range(1, WINDOWS + 1):
        _edit(both.bank / "run" / "O_2" / "run" / f"gen_{window:04d}" / "train" / "manifest.json", lambda m: m["summary"].update(updates=259))
    _edit(both.bank / "run" / "O_2" / "arm.json", lambda m: m.update(windows=[{"updates": 259}] * WINDOWS))


def _held_out(both: Both) -> None:
    _edit(both.bank / "run" / "O_4" / "run" / "presentation_ledger.json", lambda m: m["generations"]["7"].update(holdout_presented=1))


def _other_scorer(both: Both) -> None:
    both.own.score("F447", mistakes=0.002)


def _other_plan(both: Both) -> None:
    _edit(both.bank / "inputs" / "plan.json", lambda p: p.update(point=0.02))


def _did_not_learn(both: Both) -> None:
    for r in SEEDS:
        _change(both.own.scores / f"O_{r}_w12.npz", ce=both.own.loss + 0.02)    # F-435: +0.03, F-447: 0


def _one_check_missing(both: Both) -> None:
    _edit(both.own.scores / "checks.json", lambda m: m.pop("O_4_w12"))


def _loop_reads_otherwise(both: Both) -> None:
    _edit(both.own.scores / "checks.json", lambda m: m["O_4_w12"].update(loop_policy_ce=1.21))


def _no_check_at_all(both: Both) -> None:
    for scores in (both.main.scores, both.own.scores):
        (scores / "checks.json").write_text("{}")


def _another_run(both: Both) -> None:
    _edit(both.bank / "run" / "O_2" / "arm.json", lambda m: m.update(arm="O_1"))


def _other_rows(both: Both) -> None:
    (both.bank / "mixed" / "O" / "sources.json").write_text(json.dumps(["other"]))


def _other_net(both: Both) -> None:
    _change(both.main.scores / "P_5_w04.npz", net_sha256=np.asarray("P512"))


@pytest.mark.parametrize(("spoil", "problem"), [
    (_other_order, "same places in the same order"), (_other_updates, "equal updates"), (_held_out, "a held-out row was presented"),
    (_other_scorer, "F447: this scoring and run HS's differ"), (_other_plan, "plan is not run HS's"),
    (_did_not_learn, "did not learn as the main line did"), (_one_check_missing, "not checked at the same windows"),
    (_loop_reads_otherwise, "P_4_w12: this scorer and the loop's own held-out reading differ"),
    (_no_check_at_all, "not checked at the same windows"), (_another_run, "O_2: arm.json names another run"),
    (_other_rows, "O_5: arm.json names another run or other rows"), (_other_net, "P_5: the scores after window 4 come from another net")])
def test_a_failed_check_withholds_both_differences(
        extra: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spoil: Any, problem: str) -> None:
    both = Both(extra, tool, tmp_path, 0.0)
    spoil(both)
    group = both.read(monkeypatch)["group_O"]
    assert any(problem in x for x in group["problems"])
    assert set(group) == {"problems"}


def test_nothing_is_read_before_the_registered_reading_or_after_invalid(
        extra: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = Both(extra, tool, tmp_path, 0.0)
    decision = both.hs / "run" / "decision.json"
    _edit(decision, lambda d: d.update(verdict="INVALID"))
    with pytest.raises(SystemExit, match="INVALID"):
        both.read(monkeypatch)
    decision.unlink()
    with pytest.raises(SystemExit, match="registered runs come first"):
        both.read(monkeypatch)


def test_prepare_refuses_another_set_before_it_links_anything(extra: Any, tool: Any, tmp_path: Path) -> None:
    both = Both(extra, tool, tmp_path, 0.0)
    other, side = tmp_path / "other.jsonl", tmp_path / "side"
    other.write_text("{}\n")
    with pytest.raises(SystemExit, match="is not the registered set"):
        extra.cmd_prepare(extra.argparse.Namespace(hs=str(both.hs), bank=str(side), pin=str(tmp_path), loop=str(tmp_path), match=str(other)))
    assert not side.exists()


def test_a_reading_of_another_plan_is_refused(extra: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = Both(extra, tool, tmp_path, 0.0)
    _edit(both.hs / "run" / "decision.json", lambda d: d.update(registered_plan=False))
    with pytest.raises(SystemExit, match="not read from the plan in the bank"):
        both.read(monkeypatch)


def test_the_second_set_gets_the_registered_word(extra: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = Both(extra, tool, tmp_path, 0.0)
    _edit(both.hs / "run" / "decision.json", lambda d: d.update(verdict="UNRESOLVED"))
    assert both.read(monkeypatch)["match_mistakes"] == {"word": "UNRESOLVED"}


def test_the_distance_at_the_sound_moves_is_that_of_s_and_o(
        extra: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = Both(extra, tool, tmp_path, 0.0)
    for scores, group, shift in ((both.main.scores, "P", 0.02), (both.own.scores, "O", 0.01)):
        for r in SEEDS:
            path = scores / f"{group}_{r}_w12.npz"
            with np.load(path) as z:
                _change(path, better=z["better"] + np.where(np.arange(z["better"].size) >= MISTAKES, shift, 0.0))
    got = both.read(monkeypatch)["group_O"]["sound_distance"]
    assert got == {"S": pytest.approx(0.035), "O": pytest.approx(0.025), "start": pytest.approx(0.035)}


def _reading(kind: str) -> dict[str, Any]:
    low, difference, order = {"clear": (0.004, 0.014, 0.01), "small": (0.002, 0.008, 0.01), "calibration": (0.004, 0.014, -0.01),
                              "none": (-0.005, 0.001, -0.01), "wide": (-0.001, 0.014, 0.01), "below": (-0.020, -0.012, -0.03)}[kind]
    return {"margin": {"low": low, "difference": difference, "high": 2 * difference - low}, "order_right": {"low": order}}


@pytest.mark.parametrize(("kind", "want"), [("clear", (True, False)), ("small", (False, False)), ("calibration", (False, True)),
                                            ("none", (False, False)), ("wide", (False, False)), ("below", (False, False))])
def test_clearly_above_zero_asks_for_a_better_order_too(extra: Any, kind: str, want: tuple[bool, bool]) -> None:
    assert extra.above(_reading(kind), POINT) == want


@pytest.mark.parametrize(("word", "s_o", "p_o", "text"), [
    ("CARRIES OVER", "below", "none", "teach less than plain self-play"),
    ("HARM", "clear", "clear", "The broken guard decides"),
    ("CARRIES OVER", "clear", "none", "is recommended"),
    ("CARRIES OVER", "calibration", "none", "is not recommended"),
    ("DOES NOT", "clear", "clear", "Both kinds of start games teach something"),
    ("DOES NOT", "clear", "small", "No claim"),
    ("DOES NOT", "none", "clear", "not shown to teach more than plain self-play"),
    ("UNRESOLVED", "clear", "clear", "Whether they have to follow mistakes stays open"),
    ("UNRESOLVED", "clear", "calibration", "speaks for a live arm"),
    ("UNRESOLVED", "small", "clear", "Nothing here speaks for a live arm")])
def test_the_meaning_is_the_records_table(extra: Any, word: str, s_o: str, p_o: str, text: str) -> None:
    got = extra.meaning(word, False, _reading(s_o), _reading(p_o), POINT)
    assert len(got) == 1
    assert text in got[0]
    record = (RECORDS / f"{SLUG}.md").read_text()
    assert text in record


@pytest.mark.parametrize("word", ["HARM", "CARRIES OVER", "DOES NOT", "UNRESOLVED"])
def test_a_loss_of_p_is_said_beside_every_word(extra: Any, word: str) -> None:
    assert ["D is partly P's loss" in x for x in extra.meaning(word, False, _reading("clear"), _reading("below"), POINT)] == [False, True]


@pytest.mark.parametrize("s_o", ["clear", "calibration", "none", "below"])
def test_a_change_of_calibration_sends_the_arm_to_the_owner_whatever_s_minus_o_shows(extra: Any, s_o: str) -> None:
    got = " ".join(extra.meaning("CARRIES OVER", True, _reading(s_o), _reading("none"), POINT))
    assert "the live arm goes to the owner, whatever S - O shows" in got
    assert "is recommended" not in got


def test_the_registered_calibration_flag_reaches_the_report(extra: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    both = Both(extra, tool, tmp_path, 0.012)
    _edit(both.hs / "run" / "decision.json", lambda d: d.update(only_calibration_shown=True))
    group = both.read(monkeypatch)["group_O"]
    assert group["S - O"]["clearly_above_zero"]
    assert "goes to the owner" in " ".join(group["meaning"])
    assert "is recommended" not in " ".join(group["meaning"])


def _searched(extra: Any, tool: Any, bank: Path, sound_loss_of_s: float) -> dict[str, Any]:
    """Twenty mistakes (five of them moves with 100 searches) and ten sound moves. Moves: b is Stockfish's, w the wrong one, x
    a third one that Stockfish judged later. With 256 searches S plays b at every mistake, P and F-447 play x, O and F-435 play w; with 100 all play w."""
    positions = [{"kind": "mistake" if i < 20 else "sound", "game": i, "better": "b", "other": "w", "sf_better": 0.6 + i / 1000,
                  "sf_other": 0.4 + i / 1000} for i in range(30)]
    (bank / "inputs").mkdir(parents=True)
    (bank / "inputs" / "deciding.jsonl").write_text("".join(json.dumps(p) + "\n" for p in positions))
    (bank / "inputs" / "fast.json").write_text(json.dumps([i < 15 or i >= 20 for i in range(30)]))
    (bank / "run" / "searched").mkdir(parents=True)
    values = [{"set": "deciding", "position": i, "move": "x", "value": 0.6 + i / 1000 - (0.1 if i < 20 else sound_loss_of_s)} for i in range(30)]
    (bank / "run" / "judged.jsonl").write_text("".join(json.dumps(v) + "\n" for v in values))
    at_mistakes = {"S": "b", "P": "x", "O": "w", "start": "w", "F447": "x"}
    for name in [*(f"{g}_{r}" for g in "SPO" for r in SEEDS), "start", "F447"]:
        who = name.split("_")[0]
        moves = [at_mistakes[who]] * 20 + ["x" if who == "S" else "b"] * 10
        (bank / "run" / "searched" / f"{name}.json").write_text(json.dumps({"sets": {"deciding": {"moves": {"100": ["w"] * 20 + moves[20:], "256": moves}}}}))
    return extra.searched(tool, bank, extra.chosen_moves(bank))


def test_the_loss_of_the_searched_move(extra: Any, tool: Any, tmp_path: Path) -> None:
    got = _searched(extra, tool, tmp_path, 0.0)
    first = got["256 searches, mistakes"]
    assert first["S - O"]["difference"] == pytest.approx(-0.2)
    assert (first["S - P"]["difference"], first["S - P"]["n"]) == (pytest.approx(-0.1), 20)
    assert first["mean_loss"] == {"S": pytest.approx(0.0), "P": pytest.approx(0.1), "O": pytest.approx(0.2)}
    assert first["move_differs_from_F435"] == {"S": 1.0, "P": 1.0, "O": 0.0}
    assert first["for_scale_no_evidence"] == {"start": pytest.approx(0.2), "F447": pytest.approx(0.1)}
    assert (got["100 searches, mistakes, fast moves"]["S - O"]["n"], got["100 searches, mistakes, 100 searches"]["S - O"]["n"]) == (15, 5)
    assert got["S_chooses_better_moves"]


def test_better_moves_are_not_claimed_when_sound_moves_got_worse(extra: Any, tool: Any, tmp_path: Path) -> None:
    got = _searched(extra, tool, tmp_path, 0.05)
    assert got["256 searches, mistakes"]["S - O"]["high"] < 0
    assert got["256 searches, sound moves"]["mean_loss"]["S"] == pytest.approx(0.05)
    assert not got["S_chooses_better_moves"]


def _match(extra: Any, tool: Any, bank: Path, order: float, p: float = 0.47, p_apart: float = 0.0, word: str = "CARRIES OVER") -> dict[str, Any]:
    """Twelve match mistakes. S rates the better move 0.50 and the wrong one 0.49, P the better one ``p``, by turns ``p_apart`` more or less."""
    positions = [{"kind": "mistake", "game": i, "opening": i // 2, "better": "b", "other": "w", "sf_better": 0.6, "sf_other": 0.4} for i in range(12)]
    (bank / "inputs").mkdir(parents=True)
    (bank / "inputs" / "match.jsonl").write_text("".join(json.dumps(p) + "\n" for p in positions))
    better = {"S": 0.50 + order, "P": p + order, "O": 0.45, "start": 0.44, "F447": 0.46}
    nets = {}
    for name in [*(f"{g}_{r}" for g in "SPO" for r in SEEDS), "start", "F447"]:
        who = name.split("_")[0]
        nets[name] = {"match": {"better": [better[who] + (p_apart * (-1) ** i if who == "P" else 0.0) for i in range(12)], "other": [0.49] * 12, "moves": {"256": ["b" if who == "S" else "w"] * 12}}}
    return extra.match_mistakes(tool, bank, nets, word)


def test_the_mistakes_from_matches(extra: Any, tool: Any, tmp_path: Path) -> None:
    got = _match(extra, tool, tmp_path, 0.0)
    assert got["margin"]["S - P"]["difference"] == pytest.approx(0.03)
    assert (got["margin"]["S - P"]["n"], got["margin"]["S - P"]["games"]) == (12, 6)    # two games an opening: resampled together
    assert got["margin"]["S - O"]["difference"] == pytest.approx(0.05)
    assert (got["order_right"]["S - P"]["difference"], got["loss_at_256"]["S - P"]["difference"]) == (1.0, pytest.approx(-0.2))
    assert got["loss_at_256"]["mean"] == {"S": pytest.approx(0.0), **{n: pytest.approx(0.2) for n in ("P", "O", "start", "F447")}}
    assert got["reaches_match_mistakes"]


def test_the_registered_set_is_the_records(extra: Any) -> None:
    assert f"`{extra.MATCH_SHA256}`" in (RECORDS / f"{SLUG}.md").read_text()


@pytest.mark.parametrize("word", ["HARM", "DOES NOT", "UNRESOLVED"])
def test_no_sentence_about_match_mistakes_after_another_word(
        extra: Any, tool: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], word: str) -> None:
    got = _match(extra, tool, tmp_path, 0.0, word=word)
    assert got["margin"]["S - P"]["low"] > 0
    assert got["reaches_match_mistakes"] is None
    assert "reaches these mistakes" not in capsys.readouterr().out


def test_a_larger_margin_without_a_better_order_reaches_nothing(extra: Any, tool: Any, tmp_path: Path) -> None:
    got = _match(extra, tool, tmp_path, -0.1)
    assert got["margin"]["S - P"]["low"] > 0
    assert got["reaches_match_mistakes"] is False


@pytest.mark.parametrize("p_apart", [0.0, 0.1])  # P as good as S on average, with the right order everywhere or at half of the mistakes
def test_a_gain_over_o_alone_reaches_nothing(extra: Any, tool: Any, tmp_path: Path, p_apart: float) -> None:
    got = _match(extra, tool, tmp_path, 0.0, p=0.50, p_apart=p_apart)
    assert min(got[key]["S - O"]["low"] for key in ("margin", "order_right")) > 0
    assert (got["order_right"]["S - P"]["low"] > 0) is (p_apart > 0)
    assert got["reaches_match_mistakes"] is False


def test_the_search_gives_every_part_one_tree_of_its_own(extra: Any) -> None:
    calls = []

    def run(**given: Any) -> tuple[None, list[int]]:
        calls.append(given)
        return None, [b * 10 for b in given["cboards"]]

    assert extra.in_parts(run, object, list(range(1090)), 128, {"cfg": "c"}) == [10 * b for b in range(1090)]
    sizes = [len(c["cboards"]) for c in calls]
    assert (len(sizes), max(sizes), min(sizes)) == (9, 122, 121)  # nine equal parts, none above 128 and no small rest
    assert None not in {c["tree"] for c in calls}
    assert len({id(c["tree"]) for c in calls}) == 9
    assert all(c["per_game_add_noise"] == [False] * n and c["cfg"] == "c" for c, n in zip(calls, sizes, strict=True))


def test_the_extra_readings_agree_with_the_published_evidence(extra: Any) -> None:
    text = (RECORDS / f"{SLUG}.md").read_text()
    raw = (SOURCE / "extra.json").read_bytes()
    got, identity = json.loads(raw), json.loads((SOURCE / "identity_extra.json").read_text())
    registered = json.loads((SOURCE / "identity.json").read_text())
    files = identity["files_sha256"]
    assert files["run/extra.json"] == hashlib.sha256(raw).hexdigest()
    assert files["scripts/hs_extra.py"] == hashlib.sha256((SOURCE / "hs_extra.py.txt").read_bytes()).hexdigest()
    assert files["inputs/match.jsonl"] == extra.MATCH_SHA256
    assert identity["mix"]["rows"] == registered["mixes"]["S"]["rows"]
    assert {run["updates"] for run in identity["arms"].values()} == {run["updates"] for run in registered["arms"].values()}

    def number(x: float, digits: int = 4) -> str:
        return f"{x:+.{digits}f}".replace("-", "\N{MINUS SIGN}")

    def interval(r: dict[str, Any], scale: int = 1, digits: int = 4) -> str:
        return f"{number(scale * r['difference'], digits)} [{number(scale * r['low'], digits)}, {number(scale * r['high'], digits)}]"

    group = got["group_O"]
    s_o, p_o = (group["by_window"][pair]["12"] for pair in ("S - O", "P - O"))
    word = json.loads((SOURCE / "decision.json").read_text())["verdict"]
    assert got["registered_word"] == word
    assert group["problems"] == []
    assert group["meaning"] == extra.meaning(word, False, s_o, p_o, POINT)
    assert len(s_o) == len(p_o) == 10
    for name in set(s_o) - {"value_at_P_starts"}:
        shown = [interval(r[name], 100, 1) + " percentage points" if name == "order_right" else interval(r[name]) for r in (s_o, p_o)]
        assert " | ".join(shown) in text.replace("**", ""), name
    rows = {name: r for name, r in got["searched_move"].items() if name != "S_chooses_better_moves"}
    assert len(rows) == 8
    assert got["searched_move"]["S_chooses_better_moves"] is False
    for name, r in rows.items():
        assert f"{interval(r['S - O'])} | {interval(r['S - P'])}" in text.replace("**", ""), name
    second = got["match_mistakes"]
    assert second["reaches_match_mistakes"] is None
    assert f"| margin | {interval(second['margin']['S - P'])} | {interval(second['margin']['S - O'])} |" in text
    assert f"256 searches | {interval(second['loss_at_256']['S - P'])} | {interval(second['loss_at_256']['S - O'])} |" in text
    assert " | ".join(f"{interval(second['order_right'][pair], 100, 1)} percentage points" for pair in ("S - P", "S - O")) in text
    assert f"margin is {interval(s_o['margin'])}, P − O {interval(p_o['margin'])}." in " ".join(text.split())
    for name, r in rows.items():
        assert " / ".join(f"{r['mean_loss'][x]:.4f}" for x in "SPO") + " | " + " / ".join(f"{r['move_differs_from_F435'][x]:.0%}" for x in "SPO") in text, name
    margins = {"S": s_o["margin"]["by_run"]["S"], "P": p_o["margin"]["by_run"]["S"], "O": s_o["margin"]["by_run"]["P"]}
    assert " | ".join(number(float(np.mean(margins[x]))) for x in "SPO") in text
    assert f"{interval(second['order_right']['S - P'], 100, 1)} percentage points, is no finding**" in " ".join(text.split())
    for label, budgets in identity["clear_mistakes_made_again"].items():
        if label != "about":
            cells = [f"{c['count']} ({c['share']:.0%} ± {100 * c['plus_minus']:.0f})" for nets in budgets.values() for c in nets.values()]
            assert " | ".join(cells) + " |" in next(line for line in text.splitlines() if line.startswith(f"| {label} |"))
