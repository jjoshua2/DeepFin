"""VM's Stockfish panel: the registered cells, the held-out pilot rule and the verdict words. No match is run."""

from __future__ import annotations

import hashlib
import json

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


def _panel(v: list[float], q: list[float]) -> dict:
    """Every panel opening id, at both depths, with V's and Q's pair scores cycling through ``v`` and ``q``."""
    return {(s, line): {i: cyc[i % len(cyc)] for i in range(1600)}
            for s in vp.tm.DEPTHS for line, cyc in (("V", v), ("Q", q))}


@pytest.mark.parametrize(("v", "q", "word"), [
    ([0.5, 1.0, 0.5, 0.5], [0.5, 0.0, 0.5, 0.5], "PROGRESS"),  # V 0.625 against Q 0.375
    ([0.5, 0.0, 0.5, 0.5], [0.5, 1.0, 0.5, 0.5], "REGRESSION"),
])
def test_verdict_sign_is_v_minus_q(v, q, word):
    out = vp.verdict(_panel(v, q), RUNGS)
    assert out["verdict"] == word
    assert out["reported_100"] == word


def test_end_seal_is_required(tmp_path):
    tmp_path = tmp_path.resolve()
    (tmp_path / "start.json").write_text('{"syzygy": "/a:/b"}')
    (tmp_path / "end.json").write_text("{}")
    with pytest.raises(ValueError, match="end seal"):
        vp._start(tmp_path, RUNGS, "0" * 64)
    assert vp._start(tmp_path, RUNGS, vp.tm._sha(tmp_path / "end.json"))["rungs"] == RUNGS


def test_a_missing_cell_is_an_unread_decision_written_whole(tmp_path):
    rows = vp.plan(START, RUNGS)
    for r in rows[:-1]:
        (tmp_path / "cells" / r["label"]).mkdir(parents=True)
        (tmp_path / "cells" / r["label"] / "DONE").write_text("{}")
    missing = vp.missing_cells(tmp_path, rows)
    assert missing == [rows[-1]["label"]]
    data = vp.unread(missing, {"256": {"chosen": "n768"}})
    assert data["verdict"] == "UNREAD"
    target = tmp_path / "decision.json"
    vp.write_decision(target, data)
    assert json.loads(target.read_text()) == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cells", "decision.json"]  # no temporary file left
    with pytest.raises(TypeError):  # a failure while writing leaves the old file and no temporary file
        vp.write_decision(target, {"bad": object()})
    assert json.loads(target.read_text()) == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cells", "decision.json"]
    (tmp_path / "cells" / "stray").mkdir()
    (tmp_path / "cells" / "stray" / "DONE").write_text("{}")
    with pytest.raises(ValueError, match="DONE outside the plan"):
        vp.missing_cells(tmp_path, rows)


# ── A run whose parent is itself a VM run: the reference is the parent's last four nets (P), not Q ──

START2 = {"base": 351, "parent": {"kind": "VM", "run": "/x/VM-20000101"}}
PARENT_RUNGS = {"100": "e2200", "256": "n1024"}  # neither is VLC's start rung
PAIR = ("V", "P")
# sha256 of json.dumps(plan(START, RUNGS)) and of json.dumps(pilot_rows(START, "256", "n768")), computed with
# the reader at VM's registration (the file at 40ab09be2): the VLW-parent cells must not move.
VLW_PLAN_SHA = "21f350445147060abf872ac5c6b2c19d3f7f9c7f6218e2a45ec5de3bf123bbaf"
VLW_PILOT_SHA = "29497a60c418198b17b1acc30cbb9dc36a611008b143898847e982c0cf0298f6"


def _digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def test_vlw_parent_cells_are_byte_for_byte_the_registered_ones():
    vlw = dict(START, parent={"kind": "VLW", "run": "/x/VLW-20000101"})
    for start in (START, vlw):
        assert _digest(vp.plan(start, RUNGS)) == VLW_PLAN_SHA
        assert _digest(vp.pilot_rows(start, "256", "n768")) == VLW_PILOT_SHA
        assert vp.lines(start) == ("V", "Q")


def test_vm_parent_panel_is_the_runs_last_four_against_the_parents_last_four():
    rows = vp.plan(START2, RUNGS)
    assert len(rows) == 64
    assert len({r["label"] for r in rows}) == 64
    assert {r["line"] for r in rows} == {"V", "P"}
    assert {r["generation"] for r in rows if r["line"] == "V"} == {444, 445, 446, 447}
    assert {r["generation"] for r in rows if r["line"] == "P"} == {348, 349, 350, 351}
    assert {r["sims"] for r in rows} == {100, 256}
    assert {r["chunk"] for r in rows} == set(range(16))
    for r in rows:  # block j pairs V<444+j> with the parent's <348+j>; a parent cell is never labelled V
        j = next(i for i, b in enumerate(vp.tm.BLOCKS) if r["chunk"] in b)
        assert r["generation"] == (444 if r["line"] == "V" else 348) + j
        rung = RUNGS[str(r["sims"])]
        assert r["label"] == f"{rung}_{r['line']}{r['generation']}_s{r['sims']}_c{r['chunk']}"
    assert rows[0]["label"] == "e2350_V444_s100_c0"
    assert rows[1]["label"] == "e2350_P348_s100_c0"


def test_vm_parent_pilot_uses_chunks_18_and_19():
    rows = vp.pilot_rows(START2, "256", "n1024")
    assert {r["chunk"] for r in rows} == {18, 19}
    assert {(r["line"], r["generation"]) for r in rows} == {("V", 447), ("P", 351)}
    assert sorted(r["label"] for r in rows) == [
        "pilot_n1024_P351_s256_c18", "pilot_n1024_P351_s256_c19",
        "pilot_n1024_V447_s256_c18", "pilot_n1024_V447_s256_c19"]
    assert not {r["label"] for r in rows} & {r["label"] for r in vp.plan(START2, RUNGS)}


def test_parent_kind_must_be_the_recorded_one():
    with pytest.raises(ValueError, match="parent kind"):
        vp.lines({"base": 351, "parent": {"kind": "VLW", "run": "/x/VM-20000101"}})


def test_pilot_rule_from_the_parents_rung():
    assert vp.next_rung("256", {"n1024": {"V": 0.5, "P": 0.4}}, "n1024", PAIR) == {
        "chosen": "n1024", "status": "in band"}
    assert vp.next_rung("256", {"n1024": {"V": 0.85, "P": 0.75}}, "n1024", PAIR) == {"next": "n1536"}
    with pytest.raises(ValueError, match="pilot order"):  # VLC's rung is not this pilot's start
        vp.next_rung("256", {"n768": {"V": 0.5, "P": 0.4}}, "n1024", PAIR)


def _write(path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return vp.tm._sha(path)


def _vm_child(tmp_path, decision: dict | None = None):
    """A sealed VM run (base 351) whose parent is a VM run holding its last four nets, and the parent's panel
    decision. Returns the run, the decision file with its digest, and the parent's loop."""
    root = tmp_path.resolve()
    parent, run = root / "VM-20000101", root / "VM-20000102"
    loop = parent / "V" / "loop"
    rows = []
    for g in range(348, 352):
        train = loop / f"gen_{g:04d}" / "train"
        train.mkdir(parents=True)
        model = train / "model_avg.pt"
        model.write_bytes(f"parent net {g}".encode())
        digest = vp.tm._sha(model)
        seal = _write(train / "manifest.json", {
            "schema": "SIMPLE_RL_STAGE_V1", "stage": "train", "generation": g, "git": {"sha": "b" * 40, "dirty": False},
            "config": {"arch": {"_schema_version": 20, "num_layers": 8, "embed_dim": 256, "qkv_projection": "split"},
                       "realised": {"device": "cuda", "weight_average": {"sha256": digest}}},
            "outputs": {"model_avg": {"path": str(model), "sha256": digest}},
            "summary": {"weight_average": {"sha256": digest}}, "runtime": {"torch": "t"}})
        rows.append({"generation": g, "seal": _write(train.parent / "phase.json", {"train_sha": seal})})
    end = _write(parent / "end.json", {"generations": {"V": rows}})
    _write(run / "V/loop/gen_0352/train/manifest.json", {"git": {"sha": "c" * 40, "dirty": False},
                                                         "runtime": {"torch": "t"}})
    _write(run / "start.json", {"base": 351, "revision": "c" * 40, "syzygy": "/a:/b", "parent": {
        "kind": "VM", "run": str(parent), "line": "V", "loop": str(loop), "revision": "b" * 40, "end_sha256": end}})
    _write(run / "end.json", {})
    if decision is None:
        decision = {"verdict": "PROGRESS", "reported_100": "UNCLEAR",
                    "pilot": {s: {"chosen": r, "status": "in band", "scores": {}} for s, r in PARENT_RUNGS.items()}}
    file = root / "parent_decision.json"
    return run, (file, _write(file, decision)), loop


def _child_start(run, given):
    return vp._start(run, RUNGS, vp.tm._sha(run / "end.json"), given)


def test_vm_parent_pilot_starts_at_the_parent_decisions_rungs(tmp_path):
    run, given, _ = _vm_child(tmp_path)
    start = _child_start(run, given)
    assert start["start_rungs"] == PARENT_RUNGS
    assert start["rungs"] == RUNGS
    out = tmp_path / "out"  # nothing played yet: the first step is the parent's rung, not VLC's
    assert vp.pilot(run, tmp_path / "bank", out, vp.tm._sha(run / "end.json"), given) == {
        "100": {"next": "e2200", "scores": {}}, "256": {"next": "n1024", "scores": {}}}
    assert vp.parent_record(start) == {"parent": {
        "reference": "P", "end_sha256": vp.tm._sha(run.parent / "VM-20000101" / "end.json"),
        "decision_sha256": given[1]}}
    assert vp.parent_record(START) == {}


def test_parent_decision_is_required_and_its_digest_checked(tmp_path):
    run, given, _ = _vm_child(tmp_path)
    for bad in (None, (given[0], None), (None, given[1])):
        with pytest.raises(ValueError, match="needs --parent-decision"):
            _child_start(run, bad)
    with pytest.raises(ValueError, match="parent decision digest"):
        _child_start(run, (given[0], "0" * 64))
    with pytest.raises(ValueError, match="parent decision digest"):
        vp.pilot(run, tmp_path / "bank", tmp_path / "out", vp.tm._sha(run / "end.json"), (given[0], "0" * 64))


@pytest.mark.parametrize(("decision", "why"), [
    ({"verdict": "UNREAD", "reported_100": "UNREAD", "missing": ["x"],
      "pilot": {"100": {"chosen": "e2200"}, "256": {"chosen": "n1024"}}}, "parent decision is UNREAD"),
    ({"verdict": "PROGRESS", "pilot": {"100": {"chosen": "e2200"}, "256": {"next": "n1024"}}}, "no chosen rung"),
    ({"verdict": "PROGRESS", "pilot": {"100": {"chosen": "e2200"}}}, "no chosen rung"),
    ({"verdict": "PROGRESS", "pilot": {"100": {"chosen": "n1024"}, "256": {"chosen": "n1024"}}}, "no chosen rung"),
    ({"verdict": "PROGRESS"}, "no chosen rung"),
])
def test_unread_or_rungless_parent_decision_refuses(tmp_path, decision, why):
    run, given, _ = _vm_child(tmp_path, decision)
    with pytest.raises(ValueError, match=why):
        _child_start(run, given)


def test_a_parent_decision_is_refused_without_a_vm_parent(tmp_path):
    run, given, _ = _vm_child(tmp_path)
    (run / "start.json").write_text('{"syzygy": "/a:/b"}')
    with pytest.raises(ValueError, match="only for a VM parent"):
        _child_start(run, given)
    assert "start_rungs" not in _child_start(run, None)


def test_reference_nets_are_the_parents_own_sealed_files(tmp_path):
    run, given, loop = _vm_child(tmp_path)
    start = _child_start(run, given)
    for row in vp.pilot_rows(start, "256", "n1024") + vp.plan(start, RUNGS):
        if row["line"] != "P":
            continue
        model, digest, manifest, torch = vp._source(run, tmp_path / "bank", start, row)
        train = loop / f"gen_{row['generation']:04d}" / "train"
        assert (model, manifest, torch) == (train / "model_avg.pt", train / "manifest.json", "t")
        assert digest == vp.tm._sha(train / "model_avg.pt")


def _p351(run, given):
    start = _child_start(run, given)
    row = next(r for r in vp.plan(start, RUNGS) if r["label"] == "e2350_P351_s100_c6")
    return vp._source(run, run.parent / "bank", start, row)


def test_a_missing_reference_net_refuses(tmp_path):
    run, given, loop = _vm_child(tmp_path)
    (loop / "gen_0351/train/model_avg.pt").unlink()
    with pytest.raises(ValueError, match="missing or linked"):
        _p351(run, given)


def test_an_altered_reference_net_refuses(tmp_path):
    run, given, loop = _vm_child(tmp_path)
    (loop / "gen_0351/train/model_avg.pt").write_bytes(b"another net")
    with pytest.raises(ValueError, match="playing EMA seal"):
        _p351(run, given)


def test_a_reference_manifest_outside_the_parents_seal_refuses(tmp_path):
    run, given, loop = _vm_child(tmp_path)
    model = loop / "gen_0351/train/model_avg.pt"
    model.write_bytes(b"another net")  # a consistent forgery: the manifest names the new file's digest
    manifest = loop / "gen_0351/train/manifest.json"
    manifest.write_text(manifest.read_text().replace(
        hashlib.sha256(b"parent net 351").hexdigest(), vp.tm._sha(model)))
    with pytest.raises(ValueError, match="parent generation seal"):
        _p351(run, given)


def test_a_reference_generation_resealed_below_the_end_record_refuses(tmp_path):
    run, given, loop = _vm_child(tmp_path)
    gen = loop / "gen_0351"
    model, manifest = gen / "train/model_avg.pt", gen / "train/manifest.json"
    model.write_bytes(b"another net")  # model, manifest and phase.json agree; only the end record's seal differs
    manifest.write_text(manifest.read_text().replace(
        hashlib.sha256(b"parent net 351").hexdigest(), vp.tm._sha(model)))
    _write(gen / "phase.json", {"train_sha": vp.tm._sha(manifest)})
    with pytest.raises(ValueError, match="parent generation seal"):
        _p351(run, given)


def test_a_changed_parent_end_record_refuses(tmp_path):
    run, given, _ = _vm_child(tmp_path)
    (run.parent / "VM-20000101" / "end.json").write_text('{"generations": {"V": []}}')
    with pytest.raises(ValueError, match="parent end seal"):
        _child_start(run, given)


def _panel_p(v: list[float], p: list[float]) -> dict:
    return {(s, line): {i: cyc[i % len(cyc)] for i in range(1600)}
            for s in vp.tm.DEPTHS for line, cyc in (("V", v), ("P", p))}


@pytest.mark.parametrize(("v", "p", "word"), [
    ([0.5, 1.0, 0.5, 0.5], [0.5, 0.0, 0.5, 0.5], "PROGRESS"),  # the run 0.625 against the parent 0.375
    ([0.5, 0.0, 0.5, 0.5], [0.5, 1.0, 0.5, 0.5], "REGRESSION"),
    ([0.5, 1.0, 0.5, 0.0], [0.5, 0.0, 0.5, 1.0], "UNCLEAR"),  # both 0.5
])
def test_vm_parent_verdict_sign_is_run_minus_parent(v, p, word):
    out = vp.verdict(_panel_p(v, p), RUNGS, PAIR)
    assert out["verdict"] == word
    assert out["reported_100"] == word
    assert set(out["readout"]["depths"]["256"]["scores"]) == {"V", "P"}
    sign = {"PROGRESS": 1, "REGRESSION": -1, "UNCLEAR": 0}[word]
    diff = out["readout"]["depths"]["256"]["diff"]
    assert (diff > 0) - (diff < 0) == sign
