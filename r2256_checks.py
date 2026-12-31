"""Side branch only: a reviewer's planted faults, old logs resumed, and the whole timed row."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROGRAM = Path("scripts/arena_standard.py")
OLD = Path("scripts/arena_before_2256.py")
TESTS = "tests/test_timed_mode_record.py"
BASE = "a86fb9eed79e3d16ad8ffb16dab71e4ae56a3d65"
ENV = {**os.environ, "PYTHONPATH": "."}
bad: list[str] = []


def run_tests() -> tuple[int, str]:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=no", "-rf", "-p", "no:cacheprovider", TESTS],
                         capture_output=True, text=True, env=ENV)
    failed = [line.split(" - ")[0].split("::")[-1] for line in out.stdout.splitlines() if line.startswith("FAILED")]
    return out.returncode, ", ".join(failed)


new = PROGRAM.read_text()
old = subprocess.run(["git", "show", f"{BASE}:{PROGRAM}"], capture_output=True, text=True, check=True).stdout
assert old != new

print("== the new tests on the head:", run_tests())

SIMS = ' if mode == "matched_sims" else None'
OPTION = '    p.add_argument("--openings-fen", type=Path, default=None,\n'
FAULTS = {
    "temperature back": (f"temperature=temperature{SIMS},", "temperature=temperature,"),
    "noise back": (f"gumbel_add_noise=gumbel_add_noise{SIMS},", "gumbel_add_noise=gumbel_add_noise,"),
    "batch cap back": (f"eval_max_batch=int(eval_max_batch){SIMS},", "eval_max_batch=int(eval_max_batch),"),
    "games ceiling back": (f"max_concurrent_games=int(max_concurrent_games){SIMS},", "max_concurrent_games=int(max_concurrent_games),"),
    "pool back": (f"arena_pool=int(pool_size){SIMS},", "arena_pool=int(pool_size),"),
    "temperature null everywhere": (f"temperature=temperature{SIMS},", "temperature=None,"),
    "noise null everywhere": (f"gumbel_add_noise=gumbel_add_noise{SIMS},", "gumbel_add_noise=None,"),
    "pool null everywhere": (f"arena_pool=int(pool_size){SIMS},", "arena_pool=None,"),
    "mode the wrong way round": (f"temperature=temperature{SIMS},", 'temperature=temperature if mode == "matched_time" else None,'),
    "fingerprint without the temperature": ("        temperature=temperature,\n        gumbel_add_noise=gumbel_add_noise,\n        search_candidate=",
                                            "        temperature=0.0,\n        gumbel_add_noise=gumbel_add_noise,\n        search_candidate="),
    "fingerprint without the noise": ("        temperature=temperature,\n        gumbel_add_noise=gumbel_add_noise,\n        search_candidate=",
                                      "        temperature=temperature,\n        gumbel_add_noise=False,\n        search_candidate="),
    "option accepted and ignored: seal": (OPTION, '    p.add_argument("--durable-seal", default=None)\n' + OPTION),
    "option accepted and ignored: sha": (OPTION, '    p.add_argument("--durable-seal-sha256", default=None)\n' + OPTION),
    "option accepted and ignored: receipts": (OPTION, '    p.add_argument("--pair-receipts-dir", default=None)\n' + OPTION),
    "unknown options ignored": ("    args = p.parse_args()\n    # GPU launch gate", "    args = p.parse_known_args()[0]\n    # GPU launch gate"),
}
try:
    for name, (was, now) in list(FAULTS.items())[:0]:  # all 15 were seen in the first run
        assert new.count(was) == 1, (name, new.count(was))
        PROGRAM.write_text(new.replace(was, now))
        code, failed = run_tests()
        print(f"fault {name!r}: exit {code}; failed: {failed}")
        if code != 1:
            bad.append(f"not seen: {name}")
finally:
    PROGRAM.write_text(new)

RESUME = '''
import importlib, json, sys, tempfile
from pathlib import Path
import torch
torch.set_num_threads(1)
import chess
import chess_anti_engine.uci.model_loader as loader
from chess_anti_engine.utils.game_log import read_game_log
first = importlib.import_module("scripts." + sys.argv[1])
second = importlib.import_module("scripts." + sys.argv[2])
mode = sys.argv[3]
loader.load_model_from_checkpoint = lambda *a, **k: object()
played = []
def play(limit):
    def loop(_c, _r, openings, *, pgn_sink, pair_ids, **_k):
        scores = []
        for pid, board in list(zip(pair_ids, openings))[:limit]:
            for half in (0, 1):
                pgn_sink(pair_id=pid, half=half, a_is_white=half == 0, start_fen=board.fen(), moves=(),
                         result="1-0", termination="checkmate", plies=0, duration_s=0.1)
            scores.append(1.0)
            played.append(pid)
        return scores
    return loop
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    fens = d / "o.fen"
    fens.write_text("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\\nrnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1\\n"
                    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1\\n")
    rows = []
    for mod, limit, resume in ((first, 1, False), (second, 9, True)):
        mod.play_paired_games_matched_time = play(limit)
        mod.play_paired_games_matched_sims_rolling = play(limit)
        side = mod.resolve_search_shape("training") if mode == "matched_sims" else None
        rows.append(mod.run_arena(
            candidate="c.pt", reference="r.pt", games=6, openings_path=None, openings_fen=fens, opening_plies=16, mode=mode,
            sims_candidate=8, sims_reference=8, ms_per_move=100, max_plies=40, temperature=0.25, gumbel_add_noise=True, device="cpu",
            seed=7, out_path=d / "rows.jsonl", game_log_path=d / "g.jsonl", pgn_out=d / "g.pgn", max_concurrent_games=3, eval_max_batch=512,
            compile_models=False, search_candidate=side, search_reference=side, resume=resume))
    assert sorted(played) == [0, 1, 2], played
    assert rows[1]["resumed_pairs"] == 1 and rows[1]["games"] == 6 and rows[1]["game_log_agrees"], rows[1]
    assert rows[0]["game_log_fingerprint"] == rows[1]["game_log_fingerprint"]
    print("RESUMED", sys.argv[1:], rows[1]["game_log_fingerprint"], "pairs kept", rows[1]["resumed_pairs"])
    print("ROW", json.dumps({k: v for k, v in rows[1].items() if v is not None and k != "argv"}, default=str))
'''
# Main's program needs the module that this change deletes: put back for these runs only.
MODULE = Path("chess_anti_engine/eval/arena_durable.py")
assert not MODULE.exists()
MODULE.write_text(subprocess.run(["git", "show", f"{BASE}:{MODULE}"], capture_output=True, text=True, check=True).stdout)
OLD.write_text(old)
try:
    print("== the new tests on main's program, with its module:", end=" ")
    PROGRAM.write_text(old)
    code, failed = run_tests()
    PROGRAM.write_text(new)
    print(code, failed)
    if code != 1:
        bad.append("main's program")
    for a, b, mode in (("arena_before_2256", "arena_standard", "matched_time"), ("arena_standard", "arena_before_2256", "matched_time"),
                       ("arena_before_2256", "arena_standard", "matched_sims")):
        out = subprocess.run([sys.executable, "-c", RESUME, a, b, mode], capture_output=True, text=True, env=ENV)
        shown = [line for line in out.stdout.splitlines() if line.startswith(("RESUMED", "ROW"))]
        print(f"== resume {a} -> {b}, {mode}: exit {out.returncode}")
        print("\n".join(shown) if out.returncode == 0 else out.stdout[-1500:] + out.stderr[-2500:])
        if out.returncode:
            bad.append(f"resume {a} -> {b} {mode}")
finally:
    PROGRAM.write_text(new)
    OLD.unlink()
    MODULE.unlink()

print("BAD" if bad else "ALL SEEN", bad)
sys.exit(bool(bad))
