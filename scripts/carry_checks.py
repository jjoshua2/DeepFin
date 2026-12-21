"""The generation audit of a collect that carries unfinished games into the next one (simple_rl ``--carry-games``).

Such a collect finishes 3,840 games as before, but no board drains: the games still on the boards when the 3,840th
finishes are saved (``carried/NN.npz``, one file per process) and the next collect plays them on with its own net.
Used by ``tied_phase_checks.Phase.collect_check`` when a line's collect settings hold ``carry_games``, which a run sets
for all of its lines or for none (``vo_checks.CARRY_GAMES``). What differs from a closed collect:

  - openings drawn: 3,840 plus one for every board that starts empty (all of them after an empty start, else none);
  - a process's list is the games it carried in, in the previous seal's order, then its share of the new draw: each
    is finished here once or left on a board once;
  - the previous generation's saved games are an input, this one's an output, each bound by digest;
  - a generation is charged the plies it played (``plies_played``), not the whole length of the games it finished.

The first generation after an empty start finishes the shortest of its games first: shorter games and fewer draws
(70.3 against 73.3 plies, 10.2% against 11.5% draws, #2064's split check). Its row says so
(``first_after_empty_start``), and the false-resignation stop leaves it out (vn_control.resignation_rows).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scripts.tied_prepare import files, read, sha, tree

CARRIED = "carried"


def require(ok: bool, reason: str) -> None:  # tied_phase_checks' own (it imports this module)
    if not ok:
        raise ValueError(reason)


def expect(actual: dict, **values) -> None:
    for key, value in values.items():
        require(actual[key] == value, f"unexpected {key}")


def digest(root: Path) -> str:
    """A directory's sealed digest (simple_rl.common.sha256_tree's, as ``tied_phase_checks.shards``)."""
    return tree({str(q.relative_to(root)): sha(q) for q in files(root)})


def taken(prev: Path) -> list[dict]:
    """Per process, the games the previous generation left (``{"openings", "sha256"}``); [] when it left none."""
    return list(read(prev / "collect/manifest.json").get("carried_games") or [])


def dealt(games: int, boards: int, carried_in: list[dict]) -> int:
    """New openings the collect draws: the ``games`` it finishes and one for each of the ``boards`` no carried game
    takes."""
    return games + boards - sum(len(c["openings"]) for c in carried_in)


def sealed(c: dict, d: Path, prev: Path, carried_in: list[dict], procs: int, boards: int) -> list[dict]:
    """The saved games in the manifest: the previous seal's as the input (when it left any), this collect's as the
    output, one file per process, every board's game left once. Returns the games left, per process."""
    ref = None
    if carried_in:  # the previous seal's files, still as it sealed them
        before: dict = read(prev / "collect/manifest.json")["outputs"]
        ref = {"path": str(prev / "collect" / CARRIED), "sha256": before["carried_games"]["sha256"]}
        require(digest(prev / "collect" / CARRIED) == ref["sha256"], "carried games of the previous generation")
    require(c["inputs"].get("carried_games") == ref, "carried games input")
    kept = d / CARRIED
    expect(c["outputs"], carried_games={"path": str(kept), "sha256": digest(kept)})
    left = c["carried_games"]
    require(isinstance(left, list) and len(left) == procs and {q.name for q in files(kept)}
            == {f"{p:02d}.npz" for p in range(procs)}, "carried games per process")
    games_left = 0
    for p, x in enumerate(left):
        require(set(x) == {"openings", "sha256"} and x["sha256"] == sha(kept / f"{p:02d}.npz"),
                f"carried games of process {p}")
        games_left += len(x["openings"])
    require(games_left == boards, "a board without its game left")
    return left


def check_block(openings: list[dict], block: list[bytes], worker: int, procs: int, carried_in: list[dict],
                left: list[dict], g: int) -> None:
    """Process ``worker``'s finished games. Dole index i < T (the T games it carried in) is the previous seal's i-th
    game of this process; i >= T is ``openings[procs * (i - T) + worker]`` (collect's slice rule). Every entry of its
    list is finished here or left, once."""
    mine = list(carried_in[worker]["openings"]) if carried_in else []
    t = len(mine)
    ids = [*mine, *(o["id"] for o in openings[worker::procs])]
    seen: set[int] = set()
    for raw in block:
        game = json.loads(raw)
        i = game["dole_index"]
        require(type(i) is int and 0 <= i < len(ids) and i not in seen, "opening allocation")
        seen.add(i)
        expect(game, opening_id=ids[i])
        nets = game["nets"]
        if i < t:  # began under an earlier net (a game dealt just before the boundary may have no move of it)
            require(game["began"]["generation"] < g and nets == sorted(nets) and nets[-1][1] <= g, "carried game's nets")
        else:
            expect(game, book=openings[procs * (i - t) + worker]["book"],
                   began={"generation": g, "proc": worker, "dole_index": i}, nets=[[game["start_ply"], g]])
    finished = Counter(ids[i] for i in seen)
    require(finished + Counter(left[worker]["openings"]) == Counter(ids), "games finished and left")


def check_stats(st: dict, prev_stats: dict, carried_in: list[dict], left: list[dict], drawn: int, g: int) -> dict:
    """The collect's own count of what came in, what was dealt and what is left (``stats.carried``)."""
    got = st["carried"]
    expect(got, games_in=sum(len(x["openings"]) for x in carried_in), games_dealt=drawn,
           games_left=sum(len(x["openings"]) for x in left), first_after_empty_start=not carried_in,
           plies_in=prev_stats["carried"]["plies_left"] if carried_in else 0)
    by_net = got["rows_by_net"]
    require(type(got["plies_left"]) is int and got["plies_left"] >= 0 and sum(by_net.values()) == st["rows"]
            and all(int(k) <= g for k in by_net) and (bool(carried_in) or set(by_net) <= {str(g)}),
            "rows by net or plies left")
    return got


def plies_played(stats: dict) -> float:
    """Plies one collect played: its finished games' plies after the book, less the plies the games it carried in had
    when they came, plus those of the games it left. A closed collect's: its finished games' plies."""
    c = stats.get("carried")
    return stats["mean_plies_after_book"] * stats["games"] - (c["plies_in"] - c["plies_left"] if c else 0)
