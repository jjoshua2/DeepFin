"""What the sealed files of one generation show of a line's hard starts (scripts/hard_starts.py). Used by scripts/run_checks.py.

  - The list is the choice that its sealed searches and net values give, of the size that the table's share asks for.
  - The collect took all of it from the first row on, and keeps the same rows.
  - Each listed game stands at its place in the deal, and every other place holds the opening that the control's collect of the
    same generation has there. So the two lines' games differ by the list and by what the nets play, and by nothing else.

Reported beside it: the listed games' share of the games, of the rows and of the value loss (which weights a game by the root of its
rows), and the results and resignations of either source. The false-resignation stop reads all games together. CPU only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.hard_starts import LIST, NEXT_RECORD, Lists, rows_of
from scripts.tied_phase_checks import require
from scripts.tied_prepare import START_LINES, STARTS_FOLDER, STARTS_USED, read, sha
from scripts.vm_checks import GAMES


def sealed(gen: Path) -> dict[str, str]:
    """The digest of every file from which this generation's list was made, and of what was searched for the next one."""
    return {p.name: sha(p) for p in sorted((gen / STARTS_FOLDER).iterdir())}


def places(manifest: dict) -> list[int]:
    """The places in the deal that the collect gives to its list, in the list's order: its rule, written out again."""
    import numpy as np

    if START_LINES not in manifest:
        return []
    settings, g = manifest["config"]["settings"], manifest["generation"]
    digest = hashlib.sha256(repr((settings["seed"], "start-lines", g)).encode()).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    return np.random.default_rng(seed).permutation(settings["games"])[:manifest[START_LINES]["taken"]].tolist()


def starts_shown(line: str, lists: Lists, g: int, control: Path | None, *, weighting: str, holdout_frac: float) -> dict:
    """The proof for generation ``g``. ``control``: the control's collect of the same generation; None for the control itself."""
    collect, path = lists.loop / f"gen_{g:04d}/collect", lists.folder(g) / LIST
    made, n = lists.audit(g), lists.wanted
    manifest = read(collect / "manifest.json")
    record, used = manifest.get(START_LINES) or {}, collect / STARTS_USED
    want = {"path": str(path), "sha256": made["sha256"], "rows_in_file": n, "wanted": n, "taken": n, "cursor_before": 0, "cursor_after": n}
    require({k: record.get(k) for k in want} == want, f"{line}: proof of the hard starts: the collect recorded {record}, the list is {want}")
    require(manifest["outputs"][START_LINES] == {"path": str(used), "sha256": sha(used)} and used.read_bytes() == path.read_bytes(),
            f"{line}: proof of the hard starts: the rows the collect used are not the list")
    starts, mine = (collect / "starts.txt").read_text().splitlines(), places(manifest)
    require([starts[i] for i in mine] == [r["line"] for r in rows_of(path)], f"{line}: proof of the hard starts: a start is not at its place")
    games = rows_of(collect / "games.jsonl")
    source = record["sources"]
    counted = [sum(x.get("start_source") == s for x in games) for s in ("list", "book")]
    require(counted == [n, GAMES - n] == [source[s]["games"] for s in ("list", "book")] and record["share_of_games"] == n / GAMES,
            f"{line}: proof of the hard starts: {counted} games from the list and the book")
    out: dict[str, Any] = {
        "taken": n, "share_of_games": record["share_of_games"], "share_of_rows": record["share_of_rows"],
        "share_of_value_loss": value_loss_share(games, weighting, holdout_frac),
        "made": {k: made[k] for k in ("games_beside", "games_before", "failed_games", "mistakes", "read_by_the_net", "by_phase", "mean_loss", "seconds")},
        **{s: {k: source[s][k] for k in ("rows", "plies", "results", "resigned", "resign_played_out", "resigned_wrong")} for s in ("list", "book")}}
    search = lists.folder(g) / NEXT_RECORD
    if search.exists():  # not yet, while the job itself checks its collect
        out["searched_beside"] = {k: x for k, x in json.loads(search.read_text()).items() if k in ("games", "seconds", "waited_s")}
    if control is not None:
        theirs, other = (control / "starts.txt").read_text().splitlines(), {*mine, *places(read(control / "manifest.json"))}
        moved = [i for i, (a, b) in enumerate(zip(starts, theirs, strict=True)) if a != b and i not in other]
        require(not moved, f"{line}: proof of the hard starts: {len(moved)} games beside the list have another opening than the control's")
    return out


def value_loss_share(games: list[dict], weighting: str, holdout_frac: float) -> float:
    """The listed games' share of the value loss's weight, by the learn step's rule (simple_rl/game_weighting.py)."""
    from chess_anti_engine.simple_rl.common import is_holdout_game
    from chess_anti_engine.simple_rl.game_weighting import VALUE_GAME_WEIGHTINGS

    weight = {"list": 0.0, "book": 0.0}
    for x in games:
        if x["rows"] and not is_holdout_game(x["game_id"], holdout_frac):
            weight[x["start_source"]] += x["rows"] ** (1 - VALUE_GAME_WEIGHTINGS[weighting])
    return weight["list"] / sum(weight.values())
