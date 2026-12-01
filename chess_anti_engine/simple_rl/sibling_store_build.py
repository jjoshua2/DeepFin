"""Builder of the plan-ordered compressed sibling store (the format, the reader and the refusals are documented in
``sibling_store.py``). CPU only. It imports the learner (for ``plan_batches``), which the reader must not.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np

from chess_anti_engine.simple_rl.common import seed_for, sha256_file
from chess_anti_engine.simple_rl.learn import holdout_mask, plan_batches
from chess_anti_engine.simple_rl.sibling import (
    MAX_BRIDGE_PLIES, MAX_BRIDGE_UNKNOWN_FIRST, SIDECAR_MANIFEST, CollectView, _check_games_within_shards, _peak_rss_mib,
    _plan_shard, _start_board, apply_collect_regime, encode, open_collect,
)
from chess_anti_engine.simple_rl.sibling_store import (
    BLOBS, CODEC, PAIR_ARRAYS, PLAN_STORE_KIND, PLAN_STORE_VERSION, PLANES, _codec, plan_digest, step_pairs,
)

_TABLE = ("game_id", "ply_index", "action_a", "action_b", "dq", "min_visits", "holdout")


class _Replay:
    """The parent board of ``(game, ply)``, replayed as ``_write_shard`` replays it: the opening line, then the game's
    recorded moves (``_plan_shard``'s list), rebuilt from the start whenever the plan steps back."""

    def __init__(self, view: CollectView, moves_of: dict[int, list[str]]) -> None:
        self.view = view
        self.moves_of = moves_of
        self.gid: int | None = None
        self.board: chess.Board | None = None
        self.start = 0

    def at(self, gid: int, ply: int) -> chess.Board:
        if gid != self.gid or self.board is None or len(self.board.move_stack) - self.start > ply - self.start:
            game = self.view.games[gid]
            self.board, self.gid, self.start = _start_board(self.view, game), gid, int(game["start_ply"])
        board = self.board
        moves = self.moves_of[gid]
        while len(board.move_stack) - self.start < ply - self.start:
            board.push_uci(moves[len(board.move_stack) - self.start])
        return board


def _children(view: CollectView, replay: _Replay, table: dict[str, np.ndarray], ids: np.ndarray) -> np.ndarray:
    """``(2n, 175, 8, 8)`` float16: the n pairs' A children, then their B children."""
    from chess_anti_engine.moves.encode import index_to_move_for_encoding

    n = int(ids.size)
    x = np.empty((2 * n, *PLANES), dtype=np.float16)
    for j, p in enumerate(ids.tolist()):
        board = replay.at(int(table["game_id"][p]), int(table["ply_index"][p]))
        for half, col in ((0, "action_a"), (1, "action_b")):
            board.push(index_to_move_for_encoding(int(table[col][p]), board))
            x[half * n + j] = encode(board, view.enc)
            board.pop()
    return x


def build_plan_store(collect_dir: Path, out_dir: Path, *, generation: int, batch_size: int, run_seed: int,
                     rows: int = 128, k: int = 2, min_visits: float = 2.0, pair_seed: int = 0,
                     holdout_frac: float = 0.05, probe_pairs: int = 1024, max_updates: int | None = None,
                     log: Any = print) -> dict[str, Any]:
    """Write the plan store of a single-generation exact-once phase into ``out_dir`` (must not exist).

    The phase is the one ``train_generation`` runs on ``collect_dir`` as generation ``generation`` with
    ``batch_size``, the run seed ``run_seed``, no SL share and no accumulation. The trainer checks that by the plan
    digest and refuses a store built for any other plan. ``k``, ``min_visits``, ``pair_seed`` and ``holdout_frac``
    are the materialiser's (``--k``, ``--min-visits``, ``--seed``, ``--holdout-frac``). ``max_updates`` writes only
    the first updates: the store is then marked incomplete and the trainer refuses it (it is for measurement only).
    """
    t0 = time.perf_counter()
    if int(rows) < 1 or int(batch_size) < 1 or int(k) < 1 or int(probe_pairs) < 0:
        raise ValueError(f"rows {rows}, batch_size {batch_size} and k {k} must be >= 1, probe_pairs >= 0")
    if not float(min_visits) >= 1.0:
        raise ValueError(f"min_visits must be >= 1, got {min_visits}")
    if not 0.0 <= float(holdout_frac) < 1.0:
        raise ValueError(f"holdout_frac must be in [0, 1), got {holdout_frac}")
    if max_updates is not None and int(max_updates) < 0:
        raise ValueError(f"max_updates must be >= 0, got {max_updates}")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; a store is written once")
    view = open_collect(collect_dir)
    stamp = apply_collect_regime(view)
    metas = _check_games_within_shards(view)
    g = int(generation)
    keys, row_pos = [], []
    cols: dict[str, list[np.ndarray]] = {n: [] for n in _TABLE}
    moves_of: dict[int, list[str]] = {}
    counts_total: dict[str, int] = {}
    base = 0
    for si, meta in enumerate(metas):   # pass 1, the materialiser's: every game rebuilt, every root hash checked
        plan, mv, counts = _plan_shard(view, si, meta, k=int(k), min_visits=float(min_visits), seed=int(pair_seed),
                                       holdout_frac=float(holdout_frac), unit="pairs")
        keys.append((np.int64(g) << 32) | (base + np.asarray(plan["row"], np.int64)))
        for n in _TABLE:
            cols[n].append(np.asarray(plan[n]))
        moves_of.update(mv)
        for key, v in counts.items():
            counts_total[key] = counts_total.get(key, 0) + int(v)
        row_pos.append(base + np.flatnonzero(~holdout_mask(meta, float(holdout_frac))))
        base += len(meta["game_id"])
        log(f"planned shard {si}: {counts} ({time.perf_counter() - t0:.0f}s, peak RSS {_peak_rss_mib():.0f} MiB)")
    # The learner's pair index (load_sidecars') and row ids (load_window's), then the phase's plan (train_generation's).
    keys_all = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    order = np.argsort(keys_all, kind="stable")
    keys_sorted = keys_all[order]
    table = {n: np.concatenate(cols[n])[order] for n in _TABLE}
    rows_g = np.concatenate(row_pos).astype(np.int64)
    row_ids = np.stack([np.full(rows_g.size, g, np.int64), rows_g], axis=1)
    rk = (np.int64(g) << 32) | rows_g
    lo = np.searchsorted(keys_sorted, rk, side="left").astype(np.int64)
    count = (np.searchsorted(keys_sorted, rk, side="right") - lo).astype(np.int64)
    batches, _ = plan_batches(int(row_ids.shape[0]), batch_size=int(batch_size), sl_frac=0.0, sl_available=0,
                              rng=np.random.default_rng(seed_for(int(run_seed), "train", g)))
    digest = plan_digest(row_ids, batches)
    n_updates = len(batches) if max_updates is None else min(int(max_updates), len(batches))
    chunks = [step_pairs(own, lo, count, int(rows)) for own, _sl in batches[:n_updates]]
    trained = np.concatenate(chunks) if chunks else np.zeros(0, np.int64)
    if bool(table["holdout"][trained].any()):
        raise ValueError("a training row carries a pair flagged hold-out; the plan and the pair table disagree")
    probe = np.flatnonzero(table["holdout"])[: int(probe_pairs)]
    log(f"plan: {len(batches)} updates, writing {n_updates}; {trained.size} trained pairs, {probe.size} probe pairs; "
        f"digest {digest[:12]} ({time.perf_counter() - t0:.0f}s)")
    tmp = out_dir.with_name(f".{out_dir.name}.tmp")
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    codec = _codec()
    replay = _Replay(view, moves_of)
    blob_offsets = [0]
    raw_bytes = 0
    import numcodecs.blosc as nblosc

    threads = getattr(nblosc, "use_threads", None)
    setattr(nblosc, "use_threads", False)   # threaded Blosc orders its blocks by thread timing: not byte-reproducible
    try:
        with (tmp / BLOBS).open("wb") as fh:   # pass 2: the children, in plan order, one blob per update + the probe
            for c, ids in enumerate([*chunks, probe]):
                x = _children(view, replay, table, ids)
                blob = bytes(codec.encode(x)) if x.size else b""   # an update with no pairs reads nothing
                fh.write(blob)
                blob_offsets.append(blob_offsets[-1] + len(blob))
                raw_bytes += x.nbytes
                if c % 500 == 0:
                    log(f"wrote update {c} of {n_updates} ({time.perf_counter() - t0:.0f}s, "
                        f"{blob_offsets[-1] / 2**20:.0f} MiB, peak RSS {_peak_rss_mib():.0f} MiB)")
    finally:
        setattr(nblosc, "use_threads", threads)
    sel = np.concatenate([trained, probe]).astype(np.int64)
    chunk_start = np.concatenate([[0], np.cumsum([c.size for c in [*chunks, probe]])]).astype(np.int64)
    train_row = np.full(sel.size, -1, np.int64)
    train_row[: trained.size] = np.searchsorted(rk, keys_sorted[trained])
    arrays = {"chunk_start": chunk_start, "blob_offsets": np.asarray(blob_offsets, np.int64),
              "row_key": keys_sorted[sel], "train_row": train_row, **{n: table[n][sel] for n in _TABLE}}
    for name in PAIR_ARRAYS:
        np.save(tmp / f"{name}.npy", arrays[name])
    manifest = {
        "version": PLAN_STORE_VERSION, "kind": PLAN_STORE_KIND, "generation": g,
        "collect_dir": str(view.collect_dir), "collect_manifest_sha256": view.manifest_sha256,
        "plan": {"digest": digest, "updates": len(batches), "updates_written": n_updates, "batch_size": int(batch_size),
                 "run_seed": int(run_seed), "train_seed": seed_for(int(run_seed), "train", g), "sl_frac": 0.0,
                 "accum_steps": 1, "window_rows": int(row_ids.shape[0]), "sibling_rows": int(rows), "unit": "pairs"},
        "config": {"k": int(k), "seed": int(pair_seed), "weight": "min(v_A, v_B)",
                   "orientation": "A = more-visited child", "dq_pov": "parent", "min_visits": float(min_visits),
                   "holdout_frac": float(holdout_frac), "max_bridge_plies": MAX_BRIDGE_PLIES,
                   "max_bridge_unknown_first": MAX_BRIDGE_UNKNOWN_FIRST,
                   "excluded_children": "search terminal: CBoard is_game_over() or is_repetition() (2-fold)"},
        "codec": CODEC, "planes": list(PLANES), "encoding": view.enc, "history_rep_fix": stamp,
        "lines_source": view.lines_source, "complete": n_updates == len(batches),
        "totals": {**counts_total, "train_rows_with_pairs": int((count > 0).sum()), "pairs_trained": int(trained.size),
                   "probe_pairs": int(probe.size), "raw_child_bytes": int(raw_bytes),
                   "blob_bytes": int(blob_offsets[-1])},
        "files": {p.name: sha256_file(p) for p in sorted(tmp.iterdir())},
        "peak_rss_mib": _peak_rss_mib(), "wall_seconds": time.perf_counter() - t0,
    }
    (tmp / SIDECAR_MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(out_dir)
    return manifest
