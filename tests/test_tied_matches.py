"""Synthetic panel tests. Standard library only, no match process or GPU."""

import json
import math
from contextlib import contextmanager
from unittest.mock import patch

from scripts import tied_matches as tm


@contextmanager
def _refused():
    try:
        yield
    except ValueError:
        return
    raise AssertionError("invalid evidence accepted")


def _put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


def _fixture(bank):
    run = bank / "study"
    tb = f"{bank / 'low'}:{bank / 'high'}"
    revision = "a" * 40
    _put(
        run / "start.json",
        {"base": 240, "N": 8, "revision": revision, "syzygy": tb, "rungs": {"100": "e2200", "256": "n1024"}},
    )
    _put(run / "k.json", {"N": 8, "K": 7, "state": "READ"})
    _put(bank / "run_VHDnext/rungs.json", {"100": {"rung": "e2200"}, "256": {"rung": "n1024"}})
    _put(bank / tm.SF, "fake")
    search = {"vloss_weight": 1, "target_batch": 0, "tree_reuse": "cold", "gumbel": {"c_visit": 50}}
    _put(bank / tm.REF, {"search_candidate": search})
    book = [{"id": str(i), "line": "position w | a2a3 a7a6"} for i in range(1600)]
    (bank / tm.BOOK).parent.mkdir()
    (bank / tm.BOOK).write_text("".join(json.dumps(op) + "\n" for op in book))
    return run, tb, revision, search


def _model(run, row, revision):
    tied = row["line"] == "T"
    train = run / row["line"] / f"loop/gen_{row['generation']:04d}/train"
    checkpoint = train / "model_avg.pt"
    _put(checkpoint, row["generation"])
    arch = {"_schema_version": 20, "num_layers": 8, "embed_dim": 256, "qkv_projection": "split"}
    if tied:
        arch.update(_schema_version=21, loop_start=2, loop_length=4, loop_passes=2)
    sha = tm._sha(checkpoint)
    avg = {"sha256": sha}
    _put(
        train / "manifest.json",
        {
            "stage": "train",
            "generation": row["generation"],
            "schema": "SIMPLE_RL_STAGE_V1",
            "config": {"arch": arch, "realised": {"device": "cuda", "weight_average": avg}},
            "git": {"sha": revision, "dirty": False},
            "runtime": {"torch": "build"},
            "outputs": {"model_avg": {"path": str(checkpoint), "sha256": sha}},
            "summary": {"weight_average": avg},
        },
    )
    return checkpoint, sha


def _game(label, i, half):
    return {
        "label": label,
        "pair_id": i,
        "half": half,
        "we_are_white": half == 0,
        "opening_id": str(i),
        "opening_root_fen": "position w",
        "opening_uci": ["a2a3", "a7a6"],
        "moves": ["d2d4", "d7d5"],
        "plies": 2,
        "result": "1-0",
        "our_score": 1 - half,
        "termination": "rules",
        "sims": 100,
        "lc0_nodes": 4096,
        "draw_rule": "threefold",
        "lc0_reported_nodes": [4096],
    }


def test_fixed_rung_source_and_cell(tmp_path):
    run, tb, revision, search = _fixture(tmp_path)
    plan = tm.plan(run, tmp_path)
    assert len(plan) == len({row["label"] for row in plan}) == 64
    assert [r["generation"] for r in plan[::16]] == [245, 246, 247, 248]
    assert [r["generation"] for r in plan[1::16]] == [244, 245, 246, 247]
    assert [r["chunk"] for r in plan[::2][:4]] == [0, 1, 8, 9]
    assert [r["chunk"] for r in plan[::2][-4:]] == [6, 7, 14, 15]
    k = tm._json(run / "k.json")
    for bad in (dict(k, state="UNREAD"), dict(k, N=9), dict(k, K=3), dict(k, K=11)):
        _put(run / "k.json", bad)
        with _refused():
            tm.plan(run, tmp_path)
    _put(run / "k.json", k)
    row = plan[1]
    label = row["label"]
    directory = run / "cells" / label
    ckpt, sha = _model(run, row, revision)
    sf = str(tmp_path / tm.SF)
    book = str(tmp_path / tm.BOOK)
    sf_digest = tm._sha(tmp_path / tm.SF)
    book_digest = tm._sha(tmp_path / tm.BOOK)
    with patch.multiple(tm, BOOK_SHA=book_digest, SF_SHA=sf_digest, REF_SHA=tm._sha(tmp_path / tm.REF)):
        manifest = ckpt.parent / "manifest.json"
        source = tm._json(manifest)
        for field, value in (("loop_passes", 1), ("loop_start", 3), ("qkv_projection", "fused")):
            altered = tm._json(manifest)
            altered["config"]["arch"][field] = value
            _put(manifest, altered)
            with _refused():
                tm.argv(run, tmp_path, row)
            _put(manifest, source)
        args = tm.argv(run, tmp_path, row)
        assert args[:4] == ["--checkpoint", str(ckpt), "--checkpoint-sha256", sha]
        assert args[-4:] == ["--out-dir", str(directory), "--label", label]
        assert {"UCI_LimitStrength=true", "UCI_Elo=2200", "Hash=16", "Threads=1", f"SyzygyPath={tb}"} <= set(args)
        assert not {"--allow-busy-gpu", "--no-cuda-graphs", "--search-heads-only"} & set(args)
        _model(run, plan[8], revision)
        upper = tm.argv(run, tmp_path, plan[8])
        assert upper[upper.index("--lc0-nodes") + 1] == "1024"
        assert "UCI_LimitStrength=false" in upper
        assert not any(a.startswith("UCI_Elo") for a in upper)
        with _refused():
            tm.argv(run, tmp_path, dict(row, chunk=18))
        with _refused():
            tm.argv(run, tmp_path, dict(row, generation=245))
        with _refused():
            tm.argv(run, tmp_path, dict(row, rung="e2650"))
        settings: dict = {
            "label": label,
            "git_head": revision,
            "torch": "build",
            "draw_rule": "threefold",
            "max_plies": 600,
            "adjudication": "is_game_over_for_rule, then rule50_match_result <= 6 men; both sides, every ply",
            "openings": {
                "file": book,
                "sha256": book_digest,
                "pair_offset": 0,
                "pairs": 100,
                "ids": [str(i) for i in range(100)],
            },
            "ours": dict(
                checkpoint=str(ckpt),
                sha256=sha,
                sims=100,
                mode="arena matched_sims side",
                search_shape="training",
                gumbel_spec=tm.GUMBEL,
                search=search,
                **search,
                temperature=0.1,
                gumbel_add_noise=False,
                seed=2026120814,
                rng="default_rng([2026120814, 0])",
                eval_max_batch=4096,
                cuda_graphs=True,
                device="cuda",
                syzygy=tb,
                tb_max_pieces=6,
            ),
            "lc0": {
                "binary": sf,
                "cmd": [sf],
                "binary_sha256": sf_digest,
                "weights": None,
                "weights_sha256": None,
                "id": ["id name Stockfish dev-20260420-ed651aab"],
                "name": "SF_e2200",
                "procs": 8,
                "options_source": "--engine-option",
                "options": tm._opponent("e2200", tb)[1],
                "go": "go nodes 4096",
                "per_move": "ucinewgame + position fen <root> moves <...>",
                "tb_lines": ["info string Found 510 WDL and 510 DTZ tablebase files (up to 6-man)."],
            },
        }
        summary = {
            "label": label,
            "games": 200,
            "finished": 200,
            "unresolved_max_plies": 0,
            "W": 100,
            "D": 0,
            "L": 100,
            "score": 0.5,
            "terminations": {"rules": 200},
            "pair_offset": 0,
            "pairs": 100,
            "checkpoint_sha256": sha,
            "wall_s": 70,
            "ours_search_s": 61,
            "lc0_wall_s": 63,
        }
        games = [_game(label, i, h) for i in range(100) for h in (0, 1)]
        st = directory / f"settings_{label}.json"
        sm = directory / f"summary_{label}.json"
        raw = directory / f"games_{label}.jsonl"
        _put(sm, summary)
        raw.write_text("".join(json.dumps(g) + "\n" for g in games))
        for mutant in (
            dict(settings, git_head="b" * 40),
            dict(settings, ours=dict(settings["ours"], cuda_graphs=False)),
            dict(settings, ours=dict(settings["ours"], device="cpu")),
            dict(settings, ours=dict(settings["ours"], sha256="bad")),
            dict(settings, lc0=dict(settings["lc0"], options=[])),
        ):
            _put(st, mutant)
            with _refused():
                tm.check(run, tmp_path, row)
        _put(st, settings)
        for mutant in (
            dict(games[0], opening_id="wrong"),
            dict(games[0], half=1),
            dict(games[0], sims=256),
            dict(games[0], our_score=0),
            dict(games[0], lc0_reported_nodes=[]),
        ):
            raw.write_text("".join(json.dumps(g) + "\n" for g in [mutant, *games[1:]]))
            with _refused():
                tm.check(run, tmp_path, row)
        raw.write_text("".join(json.dumps(g) + "\n" for g in games))
        cap = dict(
            games[0],
            result="*",
            termination="max_plies",
            our_score=None,
            moves=["a2a3"] * 600,
            plies=600,
            lc0_reported_nodes=[4096] * 300,
        )
        cap_raw = "\n".join(json.dumps(g) for g in [cap, *games[1:]]).encode()
        cap_summary = dict(
            summary,
            W=99,
            finished=199,
            unresolved_max_plies=1,
            score=99 / 199,
            terminations={"rules": 199, "max_plies": 1},
        )
        book_rows = [json.loads(x) for x in (tmp_path / tm.BOOK).read_bytes().splitlines()[:100]]
        assert tm._games(cap_raw, row, book_rows, 4096, sha, cap_summary)[0] == 0.25
        _put(sm, dict(summary, W=99))
        with _refused():
            tm.check(run, tmp_path, row)
        assert not (directory / "DONE").exists()
        _put(sm, summary)
        tm.check(run, tmp_path, row)
        tm.check(run, tmp_path, row)
        with _refused():
            tm.decide(run, tmp_path)
        _put(sm, dict(summary, wall_s=80))
        with _refused():
            tm.check(run, tmp_path, row)
        _put(sm, summary)
        _put(ckpt, "changed")
        with _refused():
            tm.argv(run, tmp_path, row)


def test_paired_rule_and_boundaries():
    rungs = {"100": "e2200", "256": "n1024"}
    a = {i: float(i % 10 < 5) for i in range(1600)}
    b = {i: float(i % 10 < 6) for i in range(1600)}
    panel = {(s, line): a if line == "M" else b for s in (100, 256) for line in ("M", "T")}
    result = tm._readout(panel, rungs)
    d = result["depths"]["100"]
    assert result["word"] == "HELPS"
    assert d["lo"] > 0
    assert math.isclose(d["diff"], 400 * math.log10(1.5))
    assert math.isclose(d["se"], result["mean_of_depths"]["se"])
    assert d["halves"][0]["se"] > d["se"]
    panel[100, "T"] = a
    assert tm._readout(panel, rungs)["word"] == "NOT RESOLVED"
    panel[100, "M"] = b
    assert tm._readout(panel, rungs)["word"] == "HARM"
    panel[256, "T"] = {i: float(i % 10 < 8) for i in a}
    assert tm._readout(panel, rungs)["word"] == "UNREAD"
    panel[256, "T"] = dict.fromkeys(a, 0.5)
    assert tm._readout(panel, rungs)["word"] == "UNREAD"
    panel[256, "T"] = {i: float(i % 4 == 0) for i in a}
    assert tm._readout(panel, rungs)["word"] == "HARM"
    panel[256, "T"].pop(42)
    with _refused():
        tm._readout(panel, rungs)
    zero = {"readable": True, "hi": 0, "lo": 0}
    assert tm._word({"100": zero, "256": zero}) == "NOT RESOLVED"
