"""Synthetic raw Stockfish panels, with the real VTP seal and score readers."""

import json
import math
from copy import deepcopy
from unittest.mock import patch

from scripts import one_pass_games as games
from scripts import tied_matches as tm
from tests.test_tied_matches import _fixture, _game, _model, _put, _refused

REV = "b" * 40


def _cell(root, row, model, revision, bank, tb, search, threshold):
    dest = root / "cells" / row["label"]
    offset = 100 * row["chunk"]
    digest = tm._sha(model)
    nodes, opts = tm._opponent(row["rung"], tb)
    sf = str(bank / tm.SF)
    label = row["label"]
    settings = {
        "label": label,
        "torch": "build",
        "git_head": revision,
        "python": "fixture",
        "started": "2026-12-16T12:00:00-0500",
        "draw_rule": "threefold",
        "max_plies": 600,
        "adjudication": "is_game_over_for_rule, then rule50_match_result <= 6 men; both sides, every ply",
        "openings": {
            "file": str(bank / tm.BOOK),
            "sha256": tm.BOOK_SHA,
            "pairs": 100,
            "pair_offset": offset,
            "ids": [str(i) for i in range(offset, offset + 100)],
        },
        "ours": {
            **search,
            "checkpoint": str(model),
            "sha256": digest,
            "sims": row["sims"],
            "search": search,
            "search_shape": "training",
            "mode": "arena matched_sims side",
            "gumbel_spec": tm.GUMBEL,
            "seed": tm.SEED,
            "rng": f"default_rng([{tm.SEED}, {offset}])",
            "temperature": 0.1,
            "gumbel_add_noise": False,
            "cuda_graphs": True,
            "device": "cuda",
            "syzygy": tb,
            "tb_max_pieces": 6,
            "eval_max_batch": 4096,
        },
        "lc0": {
            "cmd": [sf],
            "binary": sf,
            "binary_sha256": tm.SF_SHA,
            "weights": None,
            "weights_sha256": None,
            "id": ["id name Stockfish dev-20260420-ed651aab"],
            "name": "SF_" + row["rung"],
            "procs": 8,
            "options_source": "--engine-option",
            "go": f"go nodes {nodes}",
            "options": opts,
            "per_move": "ucinewgame + position fen <root> moves <...>",
            "tb_lines": ["info string Found 510 WDL and 510 DTZ tablebase files (up to 6-man)."],
        },
    }
    _put(dest / f"settings_{label}.json", settings)
    _put(
        dest / f"summary_{label}.json",
        {
            "label": label,
            "games": 200,
            "finished": 200,
            "unresolved_max_plies": 0,
            "score": threshold / 10,
            "W": threshold * 20,
            "D": 0,
            "L": 200 - threshold * 20,
            "terminations": {"rules": 200},
            "pair_offset": offset,
            "pairs": 100,
            "checkpoint_sha256": digest,
            "wall_s": 72.0,
            "ours_search_s": 61.0,
            "lc0_wall_s": 63.0,
        },
    )
    rows = []
    for i in range(offset, offset + 100):
        for half in (0, 1):
            win = i % 10 < threshold
            g = _game(label, i, half)
            g.update(
                sims=row["sims"],
                lc0_nodes=nodes,
                lc0_reported_nodes=[nodes],
                our_score=float(win),
                result="1-0" if win != bool(half) else "0-1",
            )
            rows.append(json.dumps(g) + "\n")
    (dest / f"games_{label}.jsonl").write_text("".join(rows))
    (dest / f"{label}.pgn").write_text(f'[Event "scratch-vtp {label}"]\n' * 200)


def _ratings(cells):
    decision = games.score(cells)
    assert decision["word"] == "HELPS"
    assert math.isclose(decision["mean_of_depths"]["diff"], 400 * math.log10(1.5))
    for s in ("100", "256"):
        d = decision["depths"][s]
        assert d["scores"] == {"M": 0.5, "T": 0.6}
        assert d["totals"]["T"]["W"] == 1920
        assert d["totals"]["M"]["wall_s"] == 1152
        assert d["lo"] > 0
        assert math.isclose(d["se"], decision["mean_of_depths"]["se"])
        # In each block 200 pairs win on both lines, 40 switch to wins and 160 lose on both.
        # Scaled paired influences -1/3, 11/3, -1/2 have squared sum 600.
        assert math.isclose(d["se"], 400 / math.log(10) * math.sqrt(600 / 399) / 40)
        assert math.isclose(d["lo"], d["diff"] - 1.96 * d["se"])
    capped = deepcopy(cells)
    capped[0]["one"]["scores"][0] = 0.75
    capped[0]["one"].update(W=99, unresolved_max_plies=1)
    assert games.score(capped)["depths"]["100"]["scores"]["M"] == (800 - 0.25) / 1600
    swapped = deepcopy(cells)
    for c in swapped:
        c["one"], c["two"] = c["two"], c["one"]
    assert games.score(swapped)["word"] == "HARM"
    for c in swapped:
        c["two"].update(scores=c["one"]["scores"], W=120, L=80)
    assert games.score(swapped)["word"] == "NOT RESOLVED"
    for c in swapped:
        if c["row"]["sims"] == 256:
            c["one"].update(scores=[0.5] * 100, W=100, L=100)
    assert games.score(swapped)["word"] == "UNREAD"
    for bad in (cells[:-1], [*cells, cells[0]], cells[::-1], [cells[1], *cells[1:]]):
        with _refused():
            games.score(bad)
    for values in (
        {"scores": [0.5] * 99},
        {"scores": [True, False] * 50},
        {"W": 101},
        {"checkpoint_sha256": "different"},
    ):
        with _refused():
            games.score([{**cells[0], "one": {**cells[0]["one"], **values}}, *cells[1:]])


def test_one_pass_games(tmp_path):
    bank, run = tmp_path / "archive", tmp_path / "fresh"
    vtp, tb, revision, search = _fixture(bank)
    rows = games.schedule(vtp, bank)
    assert len(rows) == 32
    assert rows == tm.plan(vtp, bank)[1::2]
    assert [row["generation"] for row in rows[::8]] == [244, 245, 246, 247]
    checks = []
    with patch.multiple(
        tm, SF_SHA=tm._sha(bank / tm.SF), BOOK_SHA=tm._sha(bank / tm.BOOK), REF_SHA=tm._sha(bank / tm.REF)
    ):
        with _refused():
            games.argv(vtp, bank, run, tm.plan(vtp, bank)[0])
        for row in rows:
            g = row["generation"]
            old, _ = _model(vtp, row, revision)
            new = run / "actors" / f"{g}.pt"
            _put(new, ["one", g])
            args = tm.argv(vtp, bank, row)
            for key, value in (
                ("--checkpoint", str(new)),
                ("--checkpoint-sha256", tm._sha(new)),
                ("--out-dir", str(run / "cells" / row["label"])),
            ):
                args[args.index(key) + 1] = value
            assert games.argv(vtp, bank, run, row) == args
            assert "--search-heads-only" not in args
            _cell(vtp, row, old, revision, bank, tb, search, 6)
            tm.check(vtp, bank, row)
            _cell(run, row, new, REV, bank, tb, search, 5)
            checks.append(games.check(vtp, bank, run, row, REV))
        _ratings(json.loads(json.dumps(checks)))
        row = rows[-1]
        label = row["label"]
        for root, name, old_value, new_value in (
            (run, f"settings_{label}.json", b'"seed": 2026120814', b'"seed": 1'),
            (run, f"settings_{label}.json", b'"python": "fixture"', b'"python": "different"'),
            (
                run,
                f"settings_{label}.json",
                b'"cuda_graphs": true',
                b'"cuda_graphs": true, "search_heads_only_realised": true',
            ),
            (run, f"games_{label}.jsonl", b"[1024]", b"[]"),
            (run, f"summary_{label}.json", b'"wall_s": 72.0', b'"wall_s": 17.0'),
            (vtp, f"summary_{label}.json", b'"wall_s": 72.0', b'"wall_s": 74.0'),
            (run, f"{label}.pgn", b"[Event", b"[Wrong"),
        ):
            file = root / "cells" / label / name
            data = file.read_bytes()
            assert old_value in data
            file.write_bytes(data.replace(old_value, new_value, 1))
            with _refused():
                games.check(vtp, bank, run, row, REV)
            file.write_bytes(data)
        _put(run / "actors" / "247.pt", 247)
        with _refused():
            games.argv(vtp, bank, run, row)
        with _refused():
            games.check(vtp, bank, run, row, REV)
