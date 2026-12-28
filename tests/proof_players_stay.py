"""The line's shape on a runner's processor, for this branch only: 128 boards a player, seven batch sizes, 100 and 16 searches, resigning, a compiled net without compile helpers. Several generations
in one crew against fresh processes for each, byte for byte but for the clocks.

    python -u tests/proof_players_stay.py <new folder> <generations> <plies> <games a player> [module]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np


def openings(n: int) -> list[str]:
    """Different legal lines of eight plies."""
    rng, out = np.random.default_rng(5), set()
    while len(out) < n:
        b = chess.Board()
        root = b.fen()
        for _ in range(8):
            b.push(list(b.legal_moves)[int(rng.integers(b.legal_moves.count()))])
        if b.legal_moves.count() > 1 and not b.is_check():
            out.add(root + " | " + " ".join(m.uci() for m in b.move_stack))
    return sorted(out)


def main() -> int:
    root, n, plies, games = Path(sys.argv[1]), *map(int, sys.argv[2:5])
    form = sys.argv[5] if len(sys.argv) > 5 else "lean16_compiled"
    from chess_anti_engine.simple_rl import collect
    from tests import test_players_stay as t
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_collect_compiled_forward import _checkpoint, _settings

    collect._open_stockfish = quiet_stockfish
    base = root / "base"
    base.mkdir(parents=True)
    settings = _settings(forward_form=form, forward_helpers=form == "module", games=2 * games, concurrency=128, sims=100, fast_sims=16, full_prob=0.25, topk=16, c_scale=1.0, max_plies=plies,
                         rows_per_shard=2000, eval_chunk_rows=512, resign_threshold=-0.93, sf_labels=False, repetition_draw="in_tree_twofold")
    (base / "train.jsonl").write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": x}) + "\n" for i, x in enumerate(openings(5 * games))))
    nets = [_checkpoint(base / f"net{k}.pt", k) for k in (1, 2)]
    before = SimpleNamespace(root=base, settings=settings, nets=nets)
    began = time.monotonic()

    def says(*x: object) -> None:
        print(f"{time.monotonic() - began:7.1f} s", *x, flush=True)

    collect.collect_generation(gen_dir=t._gen(base, 1), generation=1, checkpoint=nets[0], train_jsonl=base / "train.jsonl", settings=settings)
    says("the first generation is sealed", (json.loads((t._gen(base, 1) / "stats.json").read_text()).get("procs") or [{}])[0].get("compiled_forward"))
    fresh, stay = (t._copy(before, root / x) for x in ("fresh", "stay"))
    bad, kinds, generations = [], set(), range(2, 2 + n)
    with t._crew(before, stay) as crew:
        assert crew.lost() is None
        for g in generations:
            stats = t._collects(before, fresh, g)
            says(f"generation {g} by fresh processes: {stats['rows']} rows, {stats['wall_seconds']:.1f} s")
            log = root / f"{g}.log"
            log.touch()
            if g % 2:
                crew.begins(t._drawn(before, stay, g), str(log))
            crew.says(str(log))
            theirs = t._collects(before, stay, g, crew, beside=g % 3 != 0)
            one, other = (t._sealed(t._gen(x, g)) for x in (fresh, stay))
            same = [k for k in one if one[k] != other[k]]
            kinds.add(one["content_sha256"])
            says(f"generation {g} by the crew: {theirs['wall_seconds']:.1f} s, {theirs['stays']}, games {theirs['games']}, search calls {theirs['gumbel_search_calls']}, leaf batches "
                 f"{theirs['gumbel_leaf_batches']}, resigned {(theirs.get('resign') or {}).get('resigned')}", "THE SAME" if not same else f"NOT THE SAME: {same}", one["content_sha256"][:16])
            says("   ", {p: {k: w[k] for k in ("rss_mib", "anon_mib", "peak_rss_mib", "files")} for p, w in sorted(crew.idle.items())}, theirs["procs"][0]["stays"]["compared"],
                 theirs["procs"][0].get("compiled_forward"))
            bad += same
    says(f"{n} generations of {2 * games} games, {len(kinds)} different ones:", "ALL THE SAME" if not bad else "NOT THE SAME")
    return int(bool(bad) or len(kinds) != n)


if __name__ == "__main__":
    sys.exit(main())
