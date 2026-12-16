"""Synthetic matched games and malformed evidence. No subprocess or device."""

from contextlib import contextmanager
import json
from unittest.mock import patch

import chess

from scripts import head_timing_games as h
from scripts import tied_matches as tm

REV = "f" * 40


@contextmanager
def _refused():
    try:
        yield
    except ValueError:
        return
    raise AssertionError("accepted invalid evidence")


def _put(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))
    return tm._sha(p)


@contextmanager
def _inputs(bank):
    tb = f"{bank / 'small'}:{bank / 'large'}"
    search = {
        "vloss_weight": 1,
        "target_batch": 0,
        "tree_reuse": "cold",
        "gumbel": {"c_visit": 50},
    }
    book = bank / tm.BOOK
    book.parent.mkdir(parents=True)
    book.write_text(
        "".join(json.dumps({"id": str(i), "line": chess.STARTING_FEN + " | f2f3 e7e5"}) + "\n" for i in range(1000))
    )
    with (
        patch.multiple(
            tm,
            BOOK_SHA=tm._sha(book),
            SF_SHA=_put(bank / tm.SF, "inert"),
            REF_SHA=_put(bank / tm.REF, {"search_candidate": search}),
        ),
        patch.multiple(
            h,
            MODEL=_put(bank / h.GEN / "train/model_avg.pt", "inert"),
            TRAIN=_put(bank / h.GEN / "train/manifest.json", {"runtime": {"torch": "fixture"}}),
            COLLECT=_put(
                bank / h.GEN / "collect/manifest.json",
                {"config": {"settings": {"syzygy": tb}}},
            ),
        ),
    ):
        yield tb, search


def test_head_arguments(tmp_path):
    bank, dest = tmp_path / "input", tmp_path / "new"
    with _inputs(bank) as (tb, _):
        for i, c in enumerate((0, 1, 8, 9)):
            for s in (100, 256):
                m = h.argv(bank, dest, i, False, s)
                t = h.argv(bank, dest, i, True, s)
                t.remove("--search-heads-only")
                assert m == t
                assert not {
                    "--search-heads-only",
                    "--allow-busy-gpu",
                    "--no-cuda-graphs",
                } & set(m)
                assert m[m.index("--pair-offset") + 1] == str(c * 100)
                assert m[m.index("--sims") + 1] == str(s)
                assert m[m.index("--lc0-nodes") + 1] == "768"
                assert m[m.index("--seed") + 1] == str(tm.SEED)
                assert m[m.index("--pairs") + 1] == "100"
                assert m[-4:] == [
                    "--out-dir",
                    str(dest),
                    "--label",
                    f"n768_Q247_s{s}_c{c}",
                ]
                assert {
                    "UCI_LimitStrength=false",
                    "Threads=1",
                    "Hash=16",
                    f"SyzygyPath={tb}",
                } <= set(m)
        for args in (
            (-1, False, 100),
            (4, True, 100),
            (False, False, 256),
            (1, True, 64),
        ):
            with _refused():
                h.argv(bank, dest, *args)
        _put(bank / h.GEN / "train/model_avg.pt", "changed")
        with _refused():
            h.argv(bank, dest, 0, False, 100)
    assert not dest.exists()


def _cell(bank, dest, tb, search, trimmed):
    label = h.argv(bank, dest, 2, trimmed, 100)[-1]
    sf = str(bank / tm.SF)
    settings = {
        "label": label,
        "git_head": REV,
        "python": str(bank / "python"),
        "torch": "fixture",
        "started": f"2026-12-16T12:00:0{int(trimmed)}+0000",
        "draw_rule": "threefold",
        "max_plies": 600,
        "adjudication": "is_game_over_for_rule, then rule50_match_result <= 6 men; both sides, every ply",
        "openings": {
            "file": str(bank / tm.BOOK),
            "sha256": tm.BOOK_SHA,
            "pair_offset": 800,
            "pairs": 100,
            "ids": list(map(str, range(800, 900))),
        },
        "ours": {
            **search,
            "checkpoint": str(bank / h.GEN / "train/model_avg.pt"),
            "sha256": h.MODEL,
            "sims": 100,
            "mode": "arena matched_sims side",
            "search_shape": "training",
            "search": search,
            "gumbel_spec": tm.GUMBEL,
            "gumbel": dict(
                search["gumbel"],
                c_puct=2.5,
                cpuct_factor=0.0,
                cpuct_base=38739.0,
                fpu_reduction=1.2,
            ),
            "temperature": 0.1,
            "gumbel_add_noise": False,
            "seed": tm.SEED,
            "rng": f"default_rng([{tm.SEED}, 800])",
            "device": "cuda",
            "cuda_graphs": True,
            "eval_max_batch": 4096,
            "syzygy": tb,
            "tb_max_pieces": 6,
            **({"search_heads_only_realised": True} if trimmed else {}),
        },
        "lc0": {
            "cmd": [sf],
            "binary": sf,
            "binary_sha256": tm.SF_SHA,
            "weights": None,
            "weights_sha256": None,
            "id": ["id name Stockfish dev-20260420-ed651aab"],
            "name": "SF_n768",
            "procs": 8,
            "options_source": "--engine-option",
            "options": tm._opponent("n768", tb)[1],
            "go": "go nodes 768",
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
            "W": 100,
            "D": 0,
            "L": 100,
            "score": 0.5,
            "terminations": {"rules": 200},
            "checkpoint_sha256": h.MODEL,
            "pair_offset": 800,
            "pairs": 100,
            "wall_s": 90.0 if trimmed else 100.0,
            "ours_search_s": 70.0,
            "lc0_wall_s": 80.0,
        },
    )
    games = [
        {
            "label": label,
            "opening_root_fen": chess.STARTING_FEN,
            "opening_uci": ["f2f3", "e7e5"],
            "opening_id": str(i),
            "pair_id": i,
            "half": a,
            "we_are_white": a == 0,
            "sims": 100,
            "lc0_nodes": 768,
            "draw_rule": "threefold",
            "moves": ["a2a3", "a7a6", "g2g4", "d8h4"],
            "plies": 4,
            "lc0_reported_nodes": [768, 768],
            "result": "0-1",
            "termination": "rules",
            "our_score": float(a),
            "t": 9.0 if trimmed else 10.0,
        }
        for i in range(800, 900)
        for a in (0, 1)
    ]
    (dest / f"games_{label}.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    (dest / f"{label}.pgn").write_text("".join(map(h._replay, games)))
    return label


def test_match_evidence(tmp_path):
    bank, m, t = tmp_path / "input", tmp_path / "m", tmp_path / "t"
    with _inputs(bank) as (tb, search):
        _cell(bank, m, tb, search, False)
        label = _cell(bank, t, tb, search, True)

        def receipt():
            return h.check(bank, t, 2, True, REV, 100)

        a, b = h.check(bank, m, 2, False, REV, 100), receipt()
        h.compare(a, b)
        assert a["identity"] == b["identity"]
        assert a["sha256"] != b["sha256"]
        assert a["games_per_s"] < b["games_per_s"]
        assert (a["games"], a["plies"], a["reports"]) == (200, 800, 400)
        with _refused():
            h.check(bank, t, 2, False, REV, 100)
        with _refused():
            h.check(bank, m, 2, True, REV, 100)
        st = t / f"settings_{label}.json"
        sm = t / f"summary_{label}.json"
        raw = t / f"games_{label}.jsonl"
        pgn = t / f"{label}.pgn"
        for file, old, new in (
            (
                st,
                b'"search_heads_only_realised": true',
                b'"search_heads_only_realised": 1',
            ),
            (st, b'"seed": 2026120814', b'"seed": 1'),
            (st, b"go nodes 768", b"go nodes 512"),
            (st, b'"c_puct": 2.5', b'"c_puct": 2.4'),
            (sm, b'"wall_s": 90.0', b'"wall_s": 60.0'),
            (sm, b'"W": 100', b'"W": 99'),
            (raw, b'"half": 0', b'"half": 1'),
            (raw, b'"opening_id": "800"', b'"opening_id": "801"'),
            (raw, b'"d8h4"', b'"d8g4"'),
            (raw, b"[768, 768]", b"[]"),
            (raw, b'"t": 9.0', b'"t": 99.0'),
            (pgn, b"Qh4#", b"Qh5"),
        ):
            original = file.read_bytes()
            assert old in original
            file.write_bytes(original.replace(old, new, 1))
            with _refused():
                receipt()
            file.write_bytes(original)
        raw.write_bytes(raw.read_bytes().replace(b"[768, 768]", b"[769, 768]", 1))
        changed = receipt()
        assert changed["median_nodes"] == b["median_nodes"]
        with _refused():
            h.compare(a, changed)
        _cell(bank, t, tb, search, True)
        # Another legal trajectory with the same WDL, ply count and node reports.
        raw.write_bytes(raw.read_bytes().replace(b"a2a3", b"a2a4", 1))
        pgn.write_bytes(pgn.read_bytes().replace(b"2. a3", b"2. a4", 1))
        different_game = receipt()
        with _refused():
            h.compare(a, different_game)
        _put(t / "unexpected", 1)
        with _refused():
            receipt()
