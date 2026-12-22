"""Per-game weighting of the simple loop's value loss (``--value-game-weighting``; opt-in, default unchanged).

The loop's WDL term is a mean over network-turn rows, so a game contributes in proportion to its number of value
rows: a 200-row game outweighs a 40-row game five times. ``value_game_weighting`` reweights each value row of a game
with ``n`` usable value rows by ``n ** -alpha``:

    position   alpha 0    every row 1 (the loop's own term; no weight is attached, the default path is untouched)
    sqrt       alpha 1/2  a game's total weight grows as sqrt(n)
    game       alpha 1    every game the same total weight

``n`` is the game's number of USABLE value rows in its whole collect: rows the WDL term reads (network-turn rows,
the term's own mask) after every filter the loop applies. It is never a minibatch count. The weights are normalised
to mean 1.0 over the phase's value rows. The mean weight in an individual batch can vary.

A game is keyed by (generation, game id); the second of two games with one id in a collect gets a key of its own
(``read_games_jsonl``). Before any weight is built the game table is verified against the collect: every game lives in
exactly one shard (shards hold whole games), every (game, ply) row is unique, no collect of the window holds a copy of
another's games (``refuse_cross_source_games``; a short game that was played twice, move for move alike, is two games),
the phase's train rows hold every row of each of their games (the hold-out split is by whole game), and, where the
collect's ``games.jsonl`` exists, each game's row count equals the ``rows`` its line records.

Everything here is numpy only; ``learn.train_generation`` attaches the weights as ``value_row_weight`` (the per-row
WDL weight ``compute_loss`` already reads) and ``scripts/value_game_weighting_screen.py`` reads the same tables for
the offline report and evaluation.
"""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

VALUE_GAME_WEIGHTINGS: dict[str, float] = {"position": 0.0, "sqrt": 0.5, "game": 1.0}
DEFAULT_VALUE_GAME_WEIGHTING = "position"
# Value rows per game; the last bin is open.
LENGTH_BIN_EDGES: tuple[int, ...] = (1, 41, 81, 121, 161, 241)
ROW_OUTCOMES = ("win", "draw", "loss")  # wdl_target 0 / 1 / 2, from the side to move
GAMES_JSONL = "games.jsonl"
MAX_PLAYED_AGAIN = 8  # games two collects may share, or one may hold twice; run VP had at most 1 in 472 generations


def exponent(scheme: str) -> float:
    if scheme not in VALUE_GAME_WEIGHTINGS:
        raise ValueError(f"value_game_weighting must be one of {sorted(VALUE_GAME_WEIGHTINGS)}, got {scheme!r}")
    return VALUE_GAME_WEIGHTINGS[scheme]


class GameTableRefused(ValueError):
    """The collect's game ids or row counts do not verify; no weight is built from them."""


@dataclass(frozen=True)
class CollectGames:
    """One collect's rows in load order (the order ``generation_shards`` / ``gather_rows`` read them)."""
    game_id: np.ndarray  # int64, per row, as stored
    key: np.ndarray  # int64, per row: its game's key in games_jsonl; the game id, but for a repeated id
    ply: np.ndarray  # int64, per row
    shard: np.ndarray  # int64, per row: index of the shard holding the row
    games_jsonl: dict[int, dict[str, Any]] | None  # key -> the game's games.jsonl line, when the collect has one
    record: dict[str, Any]


def _length_label(lo: int, hi: int | None) -> str:
    return f"{lo}+" if hi is None else f"{lo}-{hi - 1}"


def length_bin_labels() -> list[str]:
    edges = list(LENGTH_BIN_EDGES)
    return [_length_label(lo, hi) for lo, hi in zip(edges, [*edges[1:], None], strict=True)]


def length_bin(n: np.ndarray) -> np.ndarray:
    """Index into ``length_bin_labels()`` for each value-row count (n >= 1)."""
    return np.searchsorted(np.asarray(LENGTH_BIN_EDGES[1:]), np.asarray(n), side="right")


def verify_collect_games(game_id: np.ndarray, ply: np.ndarray, shard: np.ndarray,
                         games_jsonl: dict[int, dict[str, Any]] | None, *, label: str) -> dict[str, Any]:
    """The checks on one collect's game table (raises GameTableRefused); returns the verification record."""
    gid = np.asarray(game_id, dtype=np.int64)
    ply = np.asarray(ply, dtype=np.int64)
    shard = np.asarray(shard, dtype=np.int64)
    if not (gid.size == ply.size == shard.size):
        raise GameTableRefused(f"{label}: game id, ply and shard arrays differ in length")
    pairs = np.unique(np.stack([gid, shard], axis=1), axis=0) if gid.size else np.zeros((0, 2), np.int64)
    games, shards_per_game = np.unique(pairs[:, 0], return_counts=True)
    split = games[shards_per_game > 1]
    if split.size:
        raise GameTableRefused(f"{label}: {split.size} game(s) have rows in more than one shard (e.g. game "
                               f"{int(split[0])}); a shard holds whole games, so these ids are not one game each")
    keys = np.stack([gid, ply], axis=1) if gid.size else np.zeros((0, 2), np.int64)
    uniq_rows, row_counts = np.unique(keys, axis=0, return_counts=True)
    if uniq_rows.shape[0] != gid.size:
        bad = uniq_rows[row_counts > 1][0]
        raise GameTableRefused(f"{label}: {int((row_counts > 1).sum())} (game, ply) pair(s) repeat (e.g. game "
                               f"{int(bad[0])} ply {int(bad[1])})")
    record: dict[str, Any] = {"rows": int(gid.size), "games": int(games.size),
                              "shards": int(np.unique(shard).size) if shard.size else 0,
                              "games_jsonl": "absent"}
    if games_jsonl is not None:
        ids, counts = np.unique(gid, return_counts=True)
        rows_of = dict(zip(ids.tolist(), counts.tolist(), strict=True))
        # A line without "rows" (none the loop writes now) is checked for presence only.
        counted = {g: line for g, line in games_jsonl.items() if line.get("rows") is not None}
        wrong = [g for g, line in counted.items() if int(line["rows"]) != int(rows_of.get(g, 0))]
        missing = [g for g in rows_of if g not in games_jsonl]
        if wrong or missing:
            example = (f"game {wrong[0]}: games.jsonl rows {games_jsonl[wrong[0]].get('rows')}, shards "
                       f"{rows_of.get(wrong[0], 0)}") if wrong else f"game {missing[0]} has rows but no line"
            raise GameTableRefused(f"{label}: games.jsonl and the shards disagree on {len(wrong)} game(s)' row counts "
                                   f"and {len(missing)} game(s) are missing from games.jsonl ({example})")
        record["games_jsonl"] = "rows match" if len(counted) == len(games_jsonl) else (
            f"rows match on {len(counted)} line(s); {len(games_jsonl) - len(counted)} record no rows (presence only)")
        record["games_jsonl_lines"] = len(games_jsonl)
        record["games_without_rows"] = int(sum(1 for g in games_jsonl if g not in rows_of))
    return record


def read_games_jsonl(path: Path) -> dict[int, dict[str, Any]] | None:
    """The lines by game key, in the file's order. The key is the game id. A further game with the same id gets a
    negative key (ids are not negative) if it was dealt at another place; at the same place it is a doubled record."""
    if not path.is_file():
        return None
    out: dict[int, dict[str, Any]] = {}
    places: dict[int, set[Any]] = {}
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        line = json.loads(raw)
        g = int(line["game_id"])
        place, before = line.get("dole_index"), places.setdefault(g, set())
        if before and (place is None or None in before or place in before):
            raise GameTableRefused(f"{path}: game {g} has two lines, and they do not record two places in the deal "
                                   f"(dole index {[*before, place]}): a doubled record")
        out[-len(out) if before else g] = {k: line.get(k) for k in (
            "rows", "result", "resolution", "stockfish_opponent", "deepfin_color", "total_plies", "start_ply",
            "dole_index", "game_id")}
        before.add(place)
    return out


def game_keys(game_id: np.ndarray, lines: dict[int, dict[str, Any]] | None, *, label: str) -> np.ndarray:
    """Per row, its game's key in ``lines``. A collect stores its games' rows in the order of games.jsonl, so where an
    id is repeated the lines' row counts tell which rows are whose."""
    if lines is None or min(lines, default=0) >= 0:
        return game_id
    rows = [int(line["rows"] or 0) for line in lines.values()]
    if not np.array_equal(np.repeat([int(line["game_id"]) for line in lines.values()], rows), game_id):
        raise GameTableRefused(f"{label}: games.jsonl holds two games with one id, and the shards' rows do not follow "
                               "its order and row counts; they cannot be split by game")
    return np.repeat(np.asarray(list(lines), dtype=np.int64), rows)


def collect_games(collect_dir: Path) -> CollectGames:
    """The verified game table of one collect (a reference collect resolves to its source)."""
    from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta
    from chess_anti_engine.simple_rl.common import resolve_collect_dir

    shards = generation_shards(Path(collect_dir))
    metas = [shard_row_meta(s) for s in shards]
    gid = np.concatenate([np.asarray(m["game_id"], dtype=np.int64) for m in metas])
    ply = np.concatenate([np.asarray(m["ply_index"], dtype=np.int64) for m in metas])
    shard = np.concatenate([np.full(len(m["game_id"]), i, dtype=np.int64) for i, m in enumerate(metas)])
    lines = read_games_jsonl(resolve_collect_dir(Path(collect_dir)) / GAMES_JSONL)
    key = game_keys(gid, lines, label=str(collect_dir))
    record = verify_collect_games(key, ply, shard, lines, label=str(collect_dir))
    return CollectGames(game_id=gid, key=key, ply=ply, shard=shard, games_jsonl=lines, record=record)


def dense_game_index(source: np.ndarray, game_id: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(per-row game index 0..G-1, each game's source, each game's id) keyed by (source, game id)."""
    keys = np.stack([np.asarray(source, dtype=np.int64), np.asarray(game_id, dtype=np.int64)], axis=1)
    if keys.shape[0] == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.reshape(-1).astype(np.int64), uniq[:, 0], uniq[:, 1]


def stored_game_ids(keys: np.ndarray, lines: Sequence[dict[str, Any] | None]) -> np.ndarray:
    """Per game, the id its rows carry: that of its line, for a repeated id the one its key replaced."""
    return np.asarray([key if line is None else line.get("game_id", key)
                       for key, line in zip(keys, lines, strict=True)], dtype=np.int64)


def refuse_cross_source_games(game_source: np.ndarray, game_ids: np.ndarray, *, labels: Sequence[str],
                              lines: Sequence[dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Refuse a window that holds a collect beside a copy of its games; returns the games that were played again.

    A game id is a hash of the opening, the moves and the result. When the book starts over, an opening comes again
    soon, and a short game from it can be played alike: one id then stands for two games. ``lines`` are the games'
    games.jsonl lines. A copy, a union and a retarget keep them, and with them ``dole_index``, the game's place in its
    collect process's deal. So an id is taken for two games only if every line records another place; the rest of the
    line can agree for two games as well. A copy with new places would still share more than ``MAX_PLAYED_AGAIN``."""
    ids = stored_game_ids(game_ids, lines)  # not the keys: a copy of a repeated game is found as well
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    holders: dict[int, list[int]] = {}
    for at in np.flatnonzero(counts[inverse.reshape(-1)] > 1):
        holders.setdefault(int(ids[at]), []).append(int(at))
    again: list[dict[str, Any]] = []
    shared: Counter[tuple[str, str]] = Counter()
    refused = ""
    for g, held in holders.items():
        collects = [str(labels[int(game_source[at])]) for at in held]
        places = [(lines[at] or {}).get("dole_index") for at in held]
        again.append({"game_id": g, "collects": collects, "dole_index": places})
        shared.update(itertools.combinations(collects, 2))
        if refused:
            continue
        if None in places or len(set(places)) < len(places):
            refused = f"game {g} in {collects}, dole index {places}: not each at another place in the deal"
        elif max(shared.values()) > MAX_PLAYED_AGAIN:
            refused = f"game {g} in {collects}: more than {MAX_PLAYED_AGAIN} games come twice"
    if refused:
        raise GameTableRefused(f"{len(holders)} game id(s) appear more than once in the window (e.g. "
                               f"{refused}); a copied or unioned collect beside its source would count one game twice")
    return again


def value_rows_per_game(game: np.ndarray, is_value_row: np.ndarray, n_games: int) -> np.ndarray:
    """Usable value rows per game (the WDL term's own mask), int64[n_games]."""
    return np.bincount(np.asarray(game)[np.asarray(is_value_row, dtype=bool)], minlength=int(n_games)).astype(np.int64)


def scheme_weights(game: np.ndarray, is_value_row: np.ndarray, n_per_game: np.ndarray, scheme: str) -> tuple[
        np.ndarray, float]:
    """(per-row weight, normalising constant): ``c * n ** -alpha`` on value rows, 0 elsewhere, mean 1 over value rows.

    Float64 throughout; the caller casts. A value row whose game has no value row cannot exist (n counts it)."""
    alpha = exponent(scheme)
    value = np.asarray(is_value_row, dtype=bool)
    k = int(value.sum())
    if k == 0:
        raise ValueError("value game weighting: the phase has no value row")
    n = np.asarray(n_per_game, dtype=np.float64)[np.asarray(game)]
    raw = np.where(value, np.power(np.maximum(n, 1.0), -alpha), 0.0)
    c = k / float(raw.sum())
    return raw * c, c


def game_line(lines: dict[int, dict[str, Any]] | None, game_id: int) -> dict[str, Any] | None:
    return None if lines is None else lines.get(game_id)


def wdl_targets(target: np.ndarray, rows: int) -> np.ndarray:
    t = np.asarray(target)
    if t.shape != (rows,) or t.dtype.kind not in "iuf" or not np.isin(t, (0, 1, 2)).all():
        raise ValueError("expected one finite WDL target in {0,1,2} per row")
    return t.astype(np.int64)


def binary_mask(mask: np.ndarray, rows: int) -> np.ndarray:
    m = np.asarray(mask)
    if m.shape != (rows,) or m.dtype.kind not in "biuf" or not np.isin(m, (0, 1)).all():
        raise ValueError("expected one finite binary mask entry per row")
    return m.astype(bool)


def game_result_classes(game: np.ndarray, n_games: int, *, is_value_row: np.ndarray, wdl_target: np.ndarray,
                        is_selfplay: np.ndarray | None, games_jsonl_rows: list[dict[str, Any] | None] | None = None,
                        ) -> tuple[np.ndarray, np.ndarray]:
    """(opponent label per game, result label per game).

    The opponent is ``stockfish`` when games.jsonl says ``stockfish_opponent`` (else when the game's rows carry
    ``is_selfplay`` 0), ``selfplay`` otherwise, ``unknown`` with neither. The result is DeepFin's (win / draw / loss)
    against Stockfish, ``decisive`` / ``draw`` in self-play, read off the value rows' outcome targets (side to move);
    ``mixed`` when the rows disagree with that reading."""
    game = np.asarray(game)
    value = np.asarray(is_value_row, dtype=bool)
    t = wdl_targets(wdl_target, game.size)
    counts = np.zeros((int(n_games), 3), dtype=np.int64)
    np.add.at(counts, (game[value], t[value]), 1)
    opponent = np.full(int(n_games), "unknown", dtype=object)
    if is_selfplay is not None:
        sp = np.asarray(is_selfplay, dtype=bool)
        any_sp = np.bincount(game[sp], minlength=int(n_games)) > 0
        any_sf = np.bincount(game[~sp], minlength=int(n_games)) > 0
        opponent[any_sp & ~any_sf] = "selfplay"
        opponent[any_sf & ~any_sp] = "stockfish"
        opponent[any_sp & any_sf] = "mixed"
    if games_jsonl_rows is not None:
        for i, line in enumerate(games_jsonl_rows):
            if line is not None and line.get("stockfish_opponent") is not None:
                opponent[i] = "stockfish" if line["stockfish_opponent"] else "selfplay"
            elif line is not None and opponent[i] == "unknown":
                opponent[i] = "selfplay"
    result = np.full(int(n_games), "mixed", dtype=object)
    w, d, lo = counts[:, 0], counts[:, 1], counts[:, 2]
    tot = counts.sum(axis=1)
    sf = opponent == "stockfish"
    result[sf & (w == tot) & (tot > 0)] = "win"
    result[sf & (d == tot) & (tot > 0)] = "draw"
    result[sf & (lo == tot) & (tot > 0)] = "loss"
    other = ~sf
    result[other & (d == tot) & (tot > 0)] = "draw"
    result[other & (d == 0) & (tot > 0)] = "decisive"
    result[tot == 0] = "no_value_rows"
    return opponent, result


def weight_report(game: np.ndarray, *, is_value_row: np.ndarray, wdl_target: np.ndarray, n_per_game: np.ndarray,
                  opponent: np.ndarray, result: np.ndarray,
                  schemes: Sequence[str] = tuple(VALUE_GAME_WEIGHTINGS),
                  extra: Mapping[str, np.ndarray] | None = None) -> dict[str, Any]:
    """How each scheme moves the value term's weight, by game length, row outcome, game result and opponent.

    ``extra`` adds other per-row value weights over the same rows (full length, 0 off value rows), reported beside
    the schemes, e.g. ``--value-rows-per-game``'s.

    For every group: games, value rows, the share of value rows (= the ``position`` weight share), each scheme's
    share of the total weight and its mean row weight; and, overall and per opponent, the weighted mean outcome
    target (win - loss, side to move) and Kish's effective number of rows (sum w)^2 / sum w^2."""
    game = np.asarray(game)
    value = np.asarray(is_value_row, dtype=bool)
    g = game[value]
    target = wdl_targets(wdl_target, game.size)[value]
    score = 1.0 - target.astype(np.float64)  # +1 win, 0 draw, -1 loss for the side to move
    n = np.asarray(n_per_game, dtype=np.int64)
    weights = {s: scheme_weights(game, is_value_row, n, s)[0][value] for s in schemes}
    for name, w in (extra or {}).items():  # other per-row value weights over the same rows, e.g. the row cap
        if name in weights:
            raise ValueError(f"extra weight {name!r} shadows a scheme")
        extra_weight = np.asarray(w, dtype=np.float64)
        if (extra_weight.shape != game.shape or not np.isfinite(extra_weight).all() or (extra_weight < 0).any()
                or extra_weight[~value].any() or not extra_weight[value].any()):
            raise ValueError(f"invalid extra weight {name!r}: expected finite nonnegative weights on value rows")
        weights[name] = extra_weight[value]
    labels = length_bin_labels()
    dims = {
        "length": np.asarray([labels[i] for i in length_bin(np.maximum(n[g], 1))], dtype=object),
        "row_outcome": np.asarray([ROW_OUTCOMES[i] for i in target], dtype=object),
        "game_result": np.asarray(opponent, dtype=object)[g] + "/" + np.asarray(result, dtype=object)[g],
        "opponent": np.asarray(opponent, dtype=object)[g],
    }
    total = {s: float(w.sum()) for s, w in weights.items()}
    rows_total = int(value.sum())
    out: dict[str, Any] = {"value_rows": rows_total, "games": int((n > 0).sum()), "schemes": list(weights),
                           "length_bins_value_rows": labels, "by": {}}
    for dim, lab in dims.items():
        groups: dict[str, Any] = {}
        for key in sorted({str(x) for x in lab}, key=lambda s: (labels.index(s) if s in labels else 99, s)):
            m = lab == key
            groups[key] = {
                "games": int(np.unique(g[m]).size), "value_rows": int(m.sum()),
                "row_share": float(m.sum()) / max(1, rows_total),
                "weight_share": {s: float(w[m].sum()) / total[s] for s, w in weights.items()},
                "mean_row_weight": {s: float(w[m].mean()) for s, w in weights.items()},
            }
        out["by"][dim] = groups

    def target_mean(mask: np.ndarray) -> dict[str, Any]:
        return {s: (float((w[mask] * score[mask]).sum() / w[mask].sum()) if w[mask].any() else None)
                for s, w in weights.items()}

    def kish(mask: np.ndarray) -> dict[str, Any]:
        return {s: (float(w[mask].sum() ** 2 / (w[mask] ** 2).sum()) if w[mask].any() else None)
                for s, w in weights.items()}

    every = np.ones(g.size, dtype=bool)
    out["mean_outcome_target"] = {"all": target_mean(every),
                                  **{f"opponent={k}": target_mean(dims["opponent"] == k)
                                     for k in sorted({str(x) for x in dims["opponent"]})}}
    out["kish_effective_rows"] = {"all": kish(every)}
    return out


def train_game_weights(run_dir: Path, row_ids: np.ndarray, train_rows: dict[str, Any], scheme: str) -> tuple[
        np.ndarray, dict[str, Any]]:
    """(``value_row_weight`` for the phase's train rows, the record) under ``scheme``.

    ``row_ids`` are ``learn.load_window``'s (generation, row index in that generation's collect, load order), the
    rows of ``train_rows`` in order. Value rows are the network-turn rows (the WDL term's mask)."""
    exponent(scheme)
    row_ids = np.asarray(row_ids, dtype=np.int64)
    n_rows = int(row_ids.shape[0])
    value = binary_mask(train_rows.get("is_network_turn", np.ones(n_rows)), n_rows)
    gens = [int(g) for g in np.unique(row_ids[:, 0])]
    gid = np.zeros(n_rows, dtype=np.int64)
    verification: dict[str, Any] = {}
    lines_by_gen: dict[int, dict[int, dict[str, Any]] | None] = {}
    for g in gens:
        table = collect_games(Path(run_dir) / f"gen_{g:04d}" / "collect")
        sel = row_ids[:, 0] == g
        idx = row_ids[sel, 1]
        if idx.size and (int(idx.max()) >= table.game_id.size or int(idx.min()) < 0):
            raise GameTableRefused(f"generation {g}: a train row index lies outside its collect's {table.game_id.size}"
                                   " rows")
        gid[sel] = table.key[idx]
        # Whole games: the phase holds every row of each game it trains on.
        train_games, train_counts = np.unique(table.key[idx], return_counts=True)
        all_games, all_counts = np.unique(table.key, return_counts=True)
        full = dict(zip(all_games.tolist(), all_counts.tolist(), strict=True))
        partial = [int(x) for x, c in zip(train_games, train_counts, strict=True) if full[int(x)] != int(c)]
        if partial:
            raise GameTableRefused(f"generation {g}: {len(partial)} game(s) are only partly in the phase's train rows "
                                   f"(e.g. game {partial[0]}); n would not be the whole game's value rows")
        verification[str(g)] = {**table.record, "train_games": int(train_games.size), "train_rows": int(idx.size)}
        lines_by_gen[g] = table.games_jsonl
    game, game_gen, game_ids = dense_game_index(row_ids[:, 0], gid)
    jsonl_rows = [game_line(lines_by_gen[int(gg)], int(gi)) for gg, gi in zip(game_gen, game_ids, strict=True)]
    played_again = refuse_cross_source_games(
        game_gen, game_ids, labels=[f"gen_{g:04d}" for g in range(int(max(gens)) + 1)], lines=jsonl_rows)
    n_games = int(game_ids.size)
    n = value_rows_per_game(game, value, n_games)
    weight, c = scheme_weights(game, value, n, scheme)
    target = np.asarray(train_rows["wdl_target"])
    selfplay = None
    if "is_selfplay" in train_rows and bool(np.asarray(train_rows.get("has_is_selfplay", np.ones(n_rows))).all()):
        selfplay = np.asarray(train_rows["is_selfplay"])
    opponent, result = game_result_classes(game, n_games, is_value_row=value, wdl_target=target,
                                           is_selfplay=selfplay, games_jsonl_rows=jsonl_rows)
    report = weight_report(game, is_value_row=value, wdl_target=target, n_per_game=n, opponent=opponent,
                           result=result)
    w32 = weight.astype(np.float32)
    realised_mean = float(w32[value].astype(np.float64).mean())
    record: dict[str, Any] = {
        "scheme": scheme, "exponent": exponent(scheme), "normaliser": c,
        "value_rows": int(value.sum()), "games": int((n > 0).sum()),
        "value_rows_per_game": {"min": int(n[n > 0].min()), "median": float(np.median(n[n > 0])),
                                "max": int(n.max())},
        "realised_mean_weight": realised_mean,
        "realised_weight_range": [float(w32[value].min()), float(w32[value].max())],
        "verification": verification, "report": report,
        **({"played_again": played_again} if played_again else {}),
    }
    if not math.isclose(realised_mean, 1.0, rel_tol=1e-4):
        raise RuntimeError(f"value game weighting: realised mean weight {realised_mean}, not 1")
    return w32, record


# ---------------------------------------------------------------------------
# Offline screen: value calibration and loss on held-out whole games
# ---------------------------------------------------------------------------

ECE_BINS = 10
PAIRED_METRICS = ("nll", "brier", "bias")


def row_value_metrics(wdl_logits: np.ndarray, wdl_target: np.ndarray) -> dict[str, np.ndarray]:
    """Per row, against the game outcome (side to move): NLL, Brier (sum over W/D/L), the predicted expected score
    E = p_W - p_L, the outcome score s = +1 / 0 / -1 and the signed error E - s ("bias")."""
    z = np.asarray(wdl_logits)
    if z.ndim != 2 or z.shape[1] != 3 or z.dtype.kind not in "iuf" or not np.isfinite(z).all():
        raise ValueError("expected a finite (rows, 3) array of WDL logits")
    t = wdl_targets(wdl_target, len(z))
    with np.errstate(over="ignore", invalid="ignore"):
        z = z.astype(np.float64)
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    if not np.isfinite(logp).all():
        raise ValueError("nonfinite WDL log probabilities")
    p = np.exp(logp)
    onehot = np.zeros_like(p)
    onehot[np.arange(t.size), t] = 1.0
    e = p[:, 0] - p[:, 2]
    s = 1.0 - t.astype(np.float64)
    return {"nll": -logp[np.arange(t.size), t], "brier": ((p - onehot) ** 2).sum(axis=1), "expected_score": e,
            "outcome_score": s, "bias": e - s}


def _metric_mask(game: np.ndarray, mask: np.ndarray, *metrics: dict[str, np.ndarray]) -> np.ndarray:
    if game.ndim != 1 or game.dtype.kind not in "iu" or (game < 0).any():
        raise ValueError("expected nonnegative integer game indices")
    for data in metrics:
        for name, x in data.items():
            if x.shape != game.shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
                raise ValueError(f"expected one finite {name} per row")
    return binary_mask(mask, len(game))


def _group_weights(game: np.ndarray, mask: np.ndarray, how: str) -> np.ndarray:
    """Row weights over ``mask``: 1 per row ("row") or 1 / (the game's rows in the mask) ("game")."""
    w = mask.astype(np.float64)
    if how == "game":
        per = np.bincount(game[mask], minlength=int(game.max()) + 1 if game.size else 0).astype(np.float64)
        w = np.where(mask, 1.0 / np.maximum(per[game], 1.0), 0.0)
    return w


def calibration_summary(game: np.ndarray, mask: np.ndarray, m: dict[str, np.ndarray], how: str) -> dict[str, Any]:
    """Weighted NLL, Brier, bias, |bias| and the expected-score ECE (10 equal bins of E over [-1, 1]) over ``mask``."""
    game = np.asarray(game)
    mask = _metric_mask(game, mask, m)
    if not mask.any():
        return {"rows": 0, "games": 0}
    w = _group_weights(game, mask, how)
    tot = float(w.sum())

    def wmean(x: np.ndarray) -> float:
        return float((w * x).sum() / tot)

    e, s = m["expected_score"], m["outcome_score"]
    bins = np.clip(((e + 1.0) / 2.0 * ECE_BINS).astype(np.int64), 0, ECE_BINS - 1)
    wb = np.bincount(bins, weights=w, minlength=ECE_BINS)
    eb = np.bincount(bins, weights=w * e, minlength=ECE_BINS)
    sb = np.bincount(bins, weights=w * s, minlength=ECE_BINS)
    nz = wb > 0
    ece = float((np.abs(eb[nz] - sb[nz])).sum() / tot)
    result = {"rows": int(mask.sum()), "games": int(np.unique(game[mask]).size), "nll": wmean(m["nll"]),
              "brier": wmean(m["brier"]), "bias": wmean(m["bias"]), "mean_expected_score": wmean(e),
              "mean_outcome_score": wmean(s), "ece_expected_score": ece}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite calibration result")
    return result


def paired_bootstrap(game: np.ndarray, mask: np.ndarray, arm: dict[str, np.ndarray], control: dict[str, np.ndarray],
                     *, replicates: int, seed: int, metrics: Sequence[str] = PAIRED_METRICS) -> dict[str, Any]:
    """arm - control on the SAME rows, with a game-cluster bootstrap (games resampled with replacement; every row of
    a game moves together). For each metric: the point difference and a 95% percentile interval, row-weighted and
    game-weighted (each game's mean counted once)."""
    game = np.asarray(game)
    mask = _metric_mask(game, mask, arm, control)
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    if not mask.any():
        return {"games": 0}
    local, _, _ = dense_game_index(np.zeros(int(mask.sum()), np.int64), game[mask])
    n_games = int(local.max()) + 1
    n_g = np.bincount(local, minlength=n_games).astype(np.float64)
    rng = np.random.default_rng(int(seed))
    counts = []
    remaining = int(replicates)
    while remaining > 0:
        b = min(remaining, max(1, 4_000_000 // max(n_games, 1)))
        counts.append(np.stack([np.bincount(rng.integers(0, n_games, n_games), minlength=n_games) for _ in range(b)])
                      .astype(np.float64))
        remaining -= b
    k = np.concatenate(counts, axis=0) if counts else np.zeros((0, n_games))
    out: dict[str, Any] = {"games": n_games, "rows": int(mask.sum()), "replicates": int(k.shape[0]), "seed": int(seed)}
    for name in metrics:
        d_g = np.bincount(local, weights=(arm[name] - control[name])[mask], minlength=n_games)
        row_point = float(d_g.sum() / n_g.sum())
        game_point = float((d_g / n_g).mean())
        row_boot = (k @ d_g) / (k @ n_g)
        game_boot = (k @ (d_g / n_g)) / k.sum(axis=1)
        if not (np.isfinite(row_boot).all() and np.isfinite(game_boot).all()):
            raise ValueError(f"nonfinite bootstrap draws for {name}")
        out[name] = {
            "row_weighted": {"diff": row_point, "ci95": [float(np.quantile(row_boot, 0.025)),
                                                         float(np.quantile(row_boot, 0.975))]},
            "game_weighted": {"diff": game_point, "ci95": [float(np.quantile(game_boot, 0.025)),
                                                           float(np.quantile(game_boot, 0.975))]},
        }
        for estimate in out[name].values():
            _validate_estimate(estimate)
    return out


def _validate_estimate(estimate: dict[str, Any]) -> None:
    lo, hi = estimate["ci95"]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (lo, hi, estimate["diff"])) or lo > hi:
        raise ValueError("expected a finite difference and ordered finite interval")


# The registered screen rule (docs/experiments/2026-12-15-rl-scratch-value-game-length-weighting.md).
SCREEN_ROW_NLL_TOLERANCE = 0.002  # nats per row


def screen_verdict(paired: dict[str, Any]) -> str:
    """PROMISING / HARMFUL / NEUTRAL for one arm against the control, from the overall paired NLL differences."""
    for metric in PAIRED_METRICS:
        if metric in paired:
            for how in ("game_weighted", "row_weighted"):
                _validate_estimate(paired[metric][how])
    nll = paired["nll"]
    game_hi = nll["game_weighted"]["ci95"][1]
    row_lo, row_hi = nll["row_weighted"]["ci95"]
    if row_lo > SCREEN_ROW_NLL_TOLERANCE:
        return "HARMFUL"
    if game_hi < 0.0 and row_hi < SCREEN_ROW_NLL_TOLERANCE:
        return "PROMISING"
    return "NEUTRAL"
