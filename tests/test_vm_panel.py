"""VM's Stockfish panel: the registered cells, the held-out pilot rule and the verdict words. No match is run."""

from __future__ import annotations

import pytest

from scripts import vm_panel as vp

START = {"base": 255}
RUNGS = {"100": "e2350", "256": "n768"}


def test_panel_is_sixty_four_cells_of_the_last_four_generations():
    rows = vp.plan(START, RUNGS)
    assert len(rows) == 64
    assert len({r["label"] for r in rows}) == 64
    assert {r["generation"] for r in rows if r["line"] == "V"} == {348, 349, 350, 351}
    assert {r["generation"] for r in rows if r["line"] == "Q"} == {244, 245, 246, 247}
    assert {r["sims"] for r in rows} == {100, 256}
    assert {r["chunk"] for r in rows} == set(range(16))
    for r in rows:  # block j pairs V<348+j> with Q<244+j>
        j = next(i for i, b in enumerate(vp.tm.BLOCKS) if r["chunk"] in b)
        assert r["generation"] == (348 if r["line"] == "V" else 244) + j


def test_pilot_is_held_out_and_never_in_the_panel():
    rows = vp.pilot_rows(START, "256", "n768")
    assert {r["chunk"] for r in rows} == {16, 17}
    assert {(r["line"], r["generation"]) for r in rows} == {("V", 351), ("Q", 247)}
    assert not {r["label"] for r in rows} & {r["label"] for r in vp.plan(START, RUNGS)}


@pytest.mark.parametrize(("tried", "expected"), [
    ({"n768": {"V": 0.5, "Q": 0.4}}, {"chosen": "n768", "status": "in band"}),
    ({"n768": {"V": 0.85, "Q": 0.75}}, {"next": "n1024"}),  # our nets too strong: a stronger Stockfish
    ({"n768": {"V": 0.2, "Q": 0.1}}, {"next": "n512"}),
    ({"n768": {"V": 0.85, "Q": 0.75}, "n1024": {"V": 0.72, "Q": 0.6}}, {"next": "n1536"}),
    ({"n768": {"V": 0.85, "Q": 0.75}, "n1024": {"V": 0.65, "Q": 0.5}}, {"chosen": "n1024", "status": "in band"}),
    ({"n768": {"V": 0.9, "Q": 0.8}, "n1024": {"V": 0.85, "Q": 0.75}, "n1536": {"V": 0.8, "Q": 0.74},
      "n2048": {"V": 0.76, "Q": 0.72}}, {"chosen": "n2048", "status": "nearest 0.5 after the pilot limit"}),
    ({"n768": {"V": 0.69, "Q": 0.25}}, {"next": "n512"}),  # one score below the band: a weaker Stockfish
    # One score above and one below: no rung can fix it; the panel's 0.25-0.75 rule decides.
    ({"n768": {"V": 0.75, "Q": 0.25}}, {"chosen": "n768", "status": "nearest 0.5 after the pilot limit"}),
])
def test_pilot_rule(tried, expected):
    assert vp.next_rung("256", tried) == expected


def test_pilot_must_start_at_vlcs_rung():
    with pytest.raises(ValueError, match="pilot order"):
        vp.next_rung("100", {"e2200": {"V": 0.5, "Q": 0.5}})


@pytest.mark.parametrize(("depth", "word"), [
    ({"readable": False}, "UNREAD"),
    ({"readable": True, "lo": 0.1, "hi": 30.0}, "PROGRESS"),
    ({"readable": True, "lo": -30.0, "hi": -0.1}, "REGRESSION"),
    ({"readable": True, "lo": -5.0, "hi": 20.0}, "UNCLEAR"),
    ({"readable": True, "lo": 0.0, "hi": 20.0}, "UNCLEAR"),
])
def test_verdict_words(depth, word):
    assert vp.word(depth) == word
