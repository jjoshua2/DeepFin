"""Did self-play get the network's own answers? A sample of a sealed generation of a long line, computed again with the exact net on the CPU.

The compiled forward is held against the exact network only before the first game, on opening positions, and only by means over them
(simple_rl/compiled_forward.py). What it answered in play stands in the sealed rows, so it can be looked up afterwards:

  roots    the stored prior and value of a searched position are the network's answer for it, from a batch of roots;
  leaves   a root move that got exactly one visit holds the network's value of the position after it, from a batch of leaves. A forced reply is
           played first, as the search does.

The boards are built again from the game's opening line and moves, and each one's encoding must have the hash that its row was sealed with
(simple_rl/sibling.py). Left out: a position that the rules decide, and one with six men or fewer, whose value comes from the tablebases.

    python scripts/sealed_answers.py --links DIR --name LM --books B                    the newest sealed generation, if one is due
    python scripts/sealed_answers.py --links DIR --name LM --books B --generation 640   this one, and say what was found

Without ``--generation`` it is made to be called again and again beside the line. Due is the first look at a link, and then one every ``--every``
generations; only the newest sealed one is read, and none while ``<NAME>-HOLD`` or ``CPU-QUIET`` lies beside the links. **It says nothing when
nothing is due and nothing when all is well.** Every look leaves ``B/<link>/<line>-<generation>.json`` with its numbers.

Exit codes: 0 good, or nothing due; 3 FAULT; 2 the look failed, so nothing is known. Beside a line it runs from a checkout that is not the
line's, and the end of this loop is the signal. It ends with this program's exit code (``while python ..; do`` would end with 0 at a FAULT):

    (while :; do CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 python -B scripts/sealed_answers.py --links DIR --name LM --books B || exit; sleep 300; done)

It writes only into B, which may be neither in a link nor the folder of the links, and opens the run's files for reading alone. It never comes
near the card: it refuses a build of torch with CUDA, and an environment without ``CUDA_VISIBLE_DEVICES=`` (empty), by which the GPU gate knows
that it is no GPU work.
About 40 seconds on two threads at the lowest priority. No link's folder is named on the command line, because a resume waits for whoever does that.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chess
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_chain
from scripts.run_pack import put, settled
from scripts.tied_prepare import sha

GOOD, UNKNOWN, FAULT = 0, 2, 3
FORCED = 16  # the search plays at most so many forced replies before it asks the network (g_forced_collapse_cap)
MEN = 6  # from here on the tablebases answer


@dataclass(frozen=True)
class Limits:
    """How far the answers of a form may be from the exact network's. ``prior``: half the summed difference over a position's moves; ``value``:
    the difference of W - L. ``_mean`` over the sample, ``_one`` for any single answer."""

    prior_mean: float
    value_mean: float
    prior_one: float
    value_one: float


#: By the form that the collect says it ran.
LIMITS = {
    "lean16_compiled": Limits(prior_mean=0.0035, value_mean=0.003, prior_one=0.10, value_one=0.05),
    "module": Limits(prior_mean=0.012, value_mean=0.010, prior_one=0.20, value_one=0.15),
}


@dataclass(frozen=True)
class Size:
    """What is drawn, and the least that must be found for the look to count."""

    games: int = 40  # of a shard
    rows: int = 3  # of a game
    leaves: int = 3  # of a row
    least_roots: int = 400
    least_leaves: int = 800


@dataclass
class Sample:
    """``x``: the network's input; ``value``: what is stored, for the side to move there; ``fen`` for a person."""

    x: list[np.ndarray]
    value: list[float]
    fen: list[str]


def leaf_after(board: chess.Board, action: int, rule: str) -> tuple[chess.Board, float] | None:
    """The position that the network was asked for when the search first tried ``action``, and the sign that turns the move's Q into the view of
    the side to move there. None when a rule or the tablebases answered."""
    from chess_anti_engine.moves.encode import index_to_move_for_encoding
    from chess_anti_engine.simple_rl.sibling import search_terminal

    root, b = len(board.move_stack), board.copy()
    b.push(index_to_move_for_encoding(action, b))
    sign = -1.0
    for forced in range(FORCED + 1):
        if search_terminal(b, repetition_draw=rule, root_stack_len=root) is not None or chess.popcount(b.occupied) <= MEN:
            return None
        replies = list(b.legal_moves)
        if len(replies) != 1 or forced == FORCED:
            break
        b.push(replies[0])
        sign = -sign
    return b, sign


def stored(arrs: dict[str, Any], rows: np.ndarray) -> dict[str, np.ndarray]:
    """What the search left at these rows. Read chunk by chunk: a shard's whole columns are 0.3 GB, and the players need this machine's memory."""
    return {k: np.asarray(arrs[k].oindex[rows]) for k in ("root_net_value", "root_log_prior", "root_child_visits", "root_child_q")}


def draw(view: Any, shard: Path, size: Size, rng: np.random.Generator) -> tuple[Sample, Sample, list[np.ndarray], list[np.ndarray], int]:
    """(roots, leaves, each root's moves, the stored prior over them, leaves that no network answered) of some games of one shard."""
    from chess_anti_engine.encoding.cboard_encode import CBoard, encode_cboard
    from chess_anti_engine.moves.encode import COMPACT_TO_FULL_POLICY
    from chess_anti_engine.replay.shard import open_shard_arrays
    from chess_anti_engine.simple_rl.collect import shard_row_meta
    from chess_anti_engine.simple_rl.sibling import rebuild_game

    def look(at: Sample, b: chess.Board, value: float) -> None:
        at.x.append(encode_cboard(CBoard.from_board(b), **view.enc))
        at.value.append(value)
        at.fen.append(b.fen())

    meta, chosen = shard_row_meta(shard), {}
    with open_shard_arrays(shard, lazy=True, validate=True) as (arrs, _meta):
        searched, played, has_played = (np.asarray(arrs[k][:]) for k in ("has_root_child_q", "played_move_index", "has_played_move"))
        ids = np.unique(meta["game_id"])
        for game in rng.choice(ids, min(size.games, len(ids)), replace=False):
            at = np.flatnonzero((meta["game_id"] == game) & (searched != 0))
            chosen[int(game)] = rng.choice(at, min(size.rows, len(at)), replace=False)
        rows = np.unique(np.concatenate(list(chosen.values())))
        a = stored(arrs, rows)
    roots, leaves, moves, priors, decided = Sample([], [], []), Sample([], [], []), [], [], 0
    for game, wanted in chosen.items():
        at = np.flatnonzero(meta["game_id"] == game)
        at = at[np.argsort(meta["ply_index"][at])]
        for i, board in rebuild_game(view, game, meta["ply_index"][at], meta["x_hash"][at], played[at], has_played[at]):
            if at[i] not in wanted:
                continue
            j = int(np.searchsorted(rows, at[i]))
            visits = a["root_child_visits"][j]
            kept = np.flatnonzero(visits >= 0)  # the moves that the search looked at; the prior is theirs
            look(roots, board, float(a["root_net_value"][j]))
            moves.append(np.asarray(COMPACT_TO_FULL_POLICY)[kept])
            priors.append(np.exp(a["root_log_prior"][j, kept].astype(np.float64)))
            for c in rng.permutation(np.flatnonzero(visits == 1))[: size.leaves]:
                found = leaf_after(board, int(c), view.repetition_draw)
                if found is None:
                    decided += 1
                else:
                    look(leaves, found[0], found[1] * float(a["root_child_q"][j, c]))
    return roots, leaves, moves, priors, decided


def judge(far: dict[str, np.ndarray], fens: dict[str, list[str]], limits: Limits) -> tuple[list[str], list[tuple[str, float, str]]]:
    """(what is wrong, every single answer that is too far off). ``far``: distances by ``<from>_<of>``. An answer that is not a number is far off."""
    faults, single = [], []
    for name, d in far.items():
        mean, one = (getattr(limits, f"{name.partition('_')[2]}_{x}") for x in ("mean", "one"))
        if not d.mean() <= mean:
            faults.append(f"the mean distance of {name} is {d.mean():.4f}, allowed is {mean}")
        single += [(name, float(d[i]), fens[name][i]) for i in np.flatnonzero(~(d <= one))]
    if single:
        worst = max(single, key=lambda x: np.nan_to_num(x[1], nan=np.inf))
        faults.append(f"single answers too far off: {len(single)}, the worst {worst[0]} by {worst[1]:.3f} at {worst[2]}")
    return faults, single


def look_at(collect: Path, size: Size | None = None) -> dict[str, Any]:
    """One sealed collect against the net that its manifest names: the numbers, and in ``faults`` what is wrong with them."""
    from chess_anti_engine.simple_rl.compiled_forward import exact_answers, read_answers
    from chess_anti_engine.simple_rl.sibling import apply_collect_regime, open_collect
    from chess_anti_engine.uci.model_loader import enable_search_heads_only, load_model_from_checkpoint

    size = size or Size()
    view = open_collect(collect)
    ck = settled(view.collect_dir / "manifest.json")["inputs"]["checkpoint"]
    form = settled(view.collect_dir / "stats.json").get("forward_form_realised", "module")
    if form not in LIMITS:
        raise ValueError(f"no limits are known for the forward {form!r}")
    if sha(Path(ck["path"])) != ck["sha256"]:
        raise ValueError("the net on the disk is not the one that the manifest names")
    apply_collect_regime(view)
    model = load_model_from_checkpoint(ck["path"], device="cpu").eval()
    enable_search_heads_only(model, volatility=False)
    parts: dict[str, list[np.ndarray]] = {"root_prior": [], "root_value": [], "leaf_value": []}
    fens: dict[str, list[str]] = {k: [] for k in parts}
    decided, no_moves = 0, np.zeros(0, int)
    for k, shard in enumerate(view.shards):
        roots, leaves, moves, priors, none = draw(view, shard, size, np.random.default_rng([int(collect.parent.name[4:]), k]))
        decided += none
        if roots.x:
            rows = np.repeat(np.arange(len(moves)), [len(m) for m in moves])
            prior, value = read_answers(*exact_answers(model, np.stack(roots.x), "cpu"), rows, np.concatenate(moves))
            parts["root_prior"].append(np.bincount(rows, np.abs(prior - np.concatenate(priors)), len(moves)) / 2)
            parts["root_value"].append(np.abs(value - np.array(roots.value)))
            fens["root_prior"] += roots.fen
            fens["root_value"] += roots.fen
        if leaves.x:
            _, value = read_answers(*exact_answers(model, np.stack(leaves.x), "cpu"), no_moves, no_moves)
            parts["leaf_value"].append(np.abs(value - np.array(leaves.value)))
            fens["leaf_value"] += leaves.fen
    if len(fens["root_value"]) < size.least_roots or len(fens["leaf_value"]) < size.least_leaves:
        raise ValueError(f"only {len(fens['root_value'])} roots and {len(fens['leaf_value'])} leaves were found; "
                         f"{size.least_roots} and {size.least_leaves} are needed")
    far = {k: np.concatenate(v) for k, v in parts.items()}
    faults, single = judge(far, fens, LIMITS[form])
    return {"form": form, "roots": len(fens["root_value"]), "leaves": len(fens["leaf_value"]), "answered_by_a_rule": decided,
            **{k: {"mean": float(d.mean()), "p99": float(np.quantile(d, 0.99)), "max": float(d.max())} for k, d in far.items()},
            "limits": asdict(LIMITS[form]), "faults": faults, "far_off": [list(x) for x in single[:20]],
            "net_sha256": ck["sha256"], "manifest_sha256": view.manifest_sha256}


# ── Which generation ───────────────────────────────────────────────────────


def newest(links: Path, name: str, generation: int | None = None) -> tuple[Path, str, list[int]] | None:
    """(the newest claimed link of the table ``name``, its line, the generations that it made and sealed); of the links that made ``generation``,
    when one is named."""
    runs = sorted(d for d in links.iterdir() if run_chain.named(d.name)[0] == name and run_chain.named(d.name)[1] is not None and (d / "start.json").exists())
    for run in reversed(runs):
        start = settled(run / "start.json")
        line = start["lines"][0]
        made = [g for p in (run / line / "loop").glob("gen_*/phase.json") if (g := int(p.parent.name[4:])) > start["bases"][line]]
        if generation is None or generation in made:
            return run, line, sorted(made)
    return None


def due(links: Path, name: str, books: Path, every: int, run: Path, line: str, made: list[int]) -> bool:
    if not made or any((links / x).exists() for x in (f"{name}-HOLD", "CPU-QUIET")):
        return False
    seen = [int(p.stem.partition("-")[2]) for p in (books / run.name).glob(f"{line}-*.json")]
    return not seen or made[-1] - max(seen) >= every


def in_a_link(path: Path, links: Path) -> bool:
    return any(p.parent == links and run_chain.named(p.name)[1] is not None for p in (path, *path.parents))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--links", type=Path, required=True, help="the folder in which the line's links lie side by side")
    p.add_argument("--name", required=True, help="the line's table, for example LM")
    p.add_argument("--books", type=Path, required=True, help="a folder of this program's own")
    p.add_argument("--every", type=int, default=24, help="after so many generations a look is due again")
    p.add_argument("--generation", type=int, help="of any link of the table; read now, whatever is due, and its numbers are printed")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    links, books = a.links.resolve(), a.books.resolve()
    if a.every < 1 or a.threads < 1:
        p.error("--every and --threads are at least 1")
    link = newest(links, a.name, a.generation)
    if link is None:  # silence would look like a line that is well
        p.error(f"no claimed link of {a.name} lies in {links}" + ("" if a.generation is None else f" that made and sealed generation {a.generation}"))
    run, line, made = link
    shelf = (books / run.name).resolve()
    if in_a_link(shelf, links):  # also when --books is the folder of the links
        p.error("with these --books the numbers would go into a link: nothing is written there")
    if a.generation is None and not due(links, a.name, books, a.every, run, line, made):
        return GOOD
    g = a.generation or made[-1]
    said = f"{time.strftime('%F %T')} {run.name} {line}-{g}:"
    t0 = time.monotonic()
    try:
        on_the_cpu(a.threads)
        found = look_at(run / line / "loop" / f"gen_{g:04d}" / "collect")
    except Exception as exc:  # whatever it is, nothing is known about the answers, and that has to be said
        print(f"{said} NOT CHECKED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return UNKNOWN
    word = "FAULT" if found["faults"] else "GOOD"
    book = {"run": run.name, "line": line, "generation": g, "word": word, **found, "seconds": round(time.monotonic() - t0, 1), "at": time.time()}
    put(shelf / f"{line}-{g}.json", book)
    if found["faults"]:
        print(f"{said} FAULT: {'; '.join(found['faults'])}", file=sys.stderr, flush=True)
    if a.generation is not None:
        print(json.dumps(book, indent=1))
    return FAULT if found["faults"] else GOOD


def on_the_cpu(threads: int) -> None:
    """Light, and never near the card."""
    import torch

    if torch.version.cuda is not None:
        raise RuntimeError("this build of torch can open the card, and then the line is refused it: start me with a CPU build")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("start me with CUDA_VISIBLE_DEVICES= (empty), or the GPU gate may take me for GPU work")
    os.nice(19)
    torch.set_num_threads(threads)


if __name__ == "__main__":
    sys.exit(main())
