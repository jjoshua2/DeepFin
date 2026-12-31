"""One player's play_batch at the line's settings with a stand-in net: 128 boards, 100/16 simulations, the real reset
limit. Prints the digest of all games and rows, the player's own processor time, page faults and memory."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import chess
import numpy as np
import torch

torch.set_num_threads(1)
from chess_anti_engine.replay.shard import samples_to_arrays  # noqa: E402
from chess_anti_engine.selfplay import manager, play_batch  # noqa: E402
from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs  # noqa: E402
from tests.simple_rl_helpers import QuietStockfish  # noqa: E402

ARM, GAMES = sys.argv[1], int(sys.argv[2])
FAST = int(sys.argv[3]) if len(sys.argv) > 3 else 16
FULL = int(sys.argv[4]) if len(sys.argv) > 4 else 100


def usage() -> tuple[float, int, float]:
    u = resource.getrusage(resource.RUSAGE_THREAD)
    return time.thread_time(), u.ru_minflt, u.ru_stime


def rss() -> float:
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


class Net:
    n_slots = 1
    leaf_cache_identity = 1
    LEAF_CACHE_VOLATILE_ATTRS = ("t", "faults", "sys", "rows")
    _max_batch = 4096
    supports_input_bf16_bits = False
    supports_legal_bf16 = False

    def __init__(self) -> None:
        r = np.random.default_rng(1)
        self.buf = np.zeros((4096, 175, 8, 8), np.float32)
        self.tab = (2.0 * r.standard_normal((1021, 4672))).astype(np.float32)
        self.w = r.standard_normal(175 * 64).astype(np.float32)
        self.pieces = np.zeros((175, 64), np.float32)
        self.pieces[:6], self.pieces[6:12] = 0.4, -0.4
        self.pol, self.wdl = np.zeros((4096, 4672), np.float32), np.zeros((4096, 3), np.float32)
        self.pol[:], self.wdl[:], self.buf[:] = 1.0, 1.0, 1.0
        self.t, self.faults, self.sys, self.rows = 0.0, 0, 0.0, 0

    def get_input_buffer(self, n: int, slot: int = 0) -> np.ndarray:
        return self.buf[:n]

    def _fill(self, n: int) -> None:
        flat = self.buf[:n].reshape(n, -1)
        h = flat @ self.w
        np.take(self.tab, (np.abs(h) * 1e3).astype(np.int64) % 1021, axis=0, out=self.pol[:n])
        self.wdl[:n, 0] = flat @ self.pieces.reshape(-1) + 0.5 * np.sin(h)
        self.wdl[:n, 1] = 0.3
        self.wdl[:n, 2] = 0.0
        self.rows += n

    def _timed(self, n: int) -> None:
        a = usage()
        self._fill(n)
        b = usage()
        self.t, self.faults, self.sys = self.t + b[0] - a[0], self.faults + b[1] - a[1], self.sys + b[2] - a[2]

    def evaluate_inplace(self, n: int, copy_out: bool = True, **_k: object) -> tuple[np.ndarray, np.ndarray]:
        self._timed(n)
        return self.pol[:n].copy(), self.wdl[:n].copy()

    def evaluate_inplace_async(self, n: int, slot: int = 0, **_k: object) -> tuple[torch.Tensor, torch.Tensor, None]:
        self._timed(n)
        return torch.from_numpy(self.pol[:n]), torch.from_numpy(self.wdl[:n]), None

    def evaluate_encoded(self, x: np.ndarray, relations: object = None) -> tuple[np.ndarray, np.ndarray]:
        self.buf[:len(x)] = x
        return self.evaluate_inplace(len(x))


SETTINGS = CollectSettings(**{**dict(
    games=GAMES, concurrency=128, sims=FULL, fast_sims=FAST, full_prob=0.25, topk=16, c_scale=1.0, c_visit=50.0,
    q_spread_floor=2.0, target_q_rescale=True, vloss_weight=1, gumbel_target_batch=64, repetition_draw="in_tree_twofold",
    tree_reuse=False, draw_rule="threefold", temp_start=0.0, temp_floor=0.0, temp_decay_plies=10, max_plies=int(os.environ.get("REPLAY_PLIES", "450")),
    root_noise_decay_moves=3, root_noise_decay_start_move=12, resign_threshold=-0.93, resign_consecutive=1,
    resign_playthrough=0.1, sf_labels=False, short_value_horizons="4,8",
), **json.loads(os.environ.get("REPLAY_EXTRA", "{}"))}
)

lines: list[str] = []
r = np.random.default_rng(5)
while len(lines) < GAMES:
    board = chess.Board()
    moves = []
    for _ in range(8):
        legal = list(board.legal_moves)
        moves.append(legal[int(r.integers(len(legal)))])
        board.push(moves[-1])
    if not board.is_game_over():
        lines.append(f"{chess.STARTING_FEN} | " + " ".join(m.uci() for m in moves))

resets: list[tuple[float, float, float, float]] = []
last: dict[str, int] = {}
real = manager._reset_search_tree
after: list[float] = []


def noted(tree) -> None:  # noqa: ANN001
    before, used, nodes = rss(), tree.footprint_bytes() / 2**20, tree.node_count()
    last.update(tree.memory_stats())
    t = time.perf_counter()
    real(tree)
    resets.append((before, used, nodes, time.perf_counter() - t))
    after.append(rss())


manager._reset_search_tree = noted
digest = hashlib.sha256()
rows = plies = 0


def on_rows(batch) -> None:  # noqa: ANN001
    global rows
    if batch.samples:
        rows += len(batch.samples)
        for k, v in sorted(samples_to_arrays(list(batch.samples)).items()):
            a = np.asarray(v)
            digest.update(f"{k} {a.dtype.str} {a.shape}".encode() + a.tobytes())


def on_game(a) -> None:  # noqa: ANN001
    global plies
    plies += len(a.played_move_indices)
    digest.update(repr((a.start.start_ordinal, a.game_id, a.played_move_indices, a.result, a.resolution, a.records)).encode())


net = Net()
with tempfile.TemporaryDirectory() as tmp:
    starts = Path(tmp) / "starts.txt"
    starts.write_text("\n".join(lines) + "\n")
    base = rss()
    a = usage()
    play_batch(
        None, device="cpu", rng=np.random.default_rng(3), stockfish=QuietStockfish([0.0, 1.0, 0.0]), evaluator=net,
        games=128, target_games=GAMES, fen_dole_queue=lines, game_rng_base=77, doled_game_indices=list(range(GAMES)),
        on_game_complete=on_rows, on_game_provenance=on_game, retain_samples=False,
        **build_configs(SETTINGS, {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"},
                        starts),
    )
    b = usage()
own = b[0] - a[0] - net.t
reset_ms = [1e3 * x[3] for x in resets]
print(f"{ARM:5} sims {FULL}/{FAST} games {GAMES} plies {plies} rows {rows} net rows {net.rows} digest {digest.hexdigest()[:16]} | "
      f"own {1e6 * own / plies:6.0f} us a ply, of it kernel {1e6 * (b[2] - a[2] - net.sys) / plies:5.0f} | "
      f"faults a ply {(b[1] - a[1] - net.faults) / plies:6.1f} | resets {len(resets)}", flush=True)
if resets:
    print(f"      at a reset: nodes {int(np.mean([x[2] for x in resets]))} max {int(max(x[2] for x in resets))}, footprint MiB mean "
          f"{np.mean([x[1] for x in resets]):.0f} max {max(x[1] for x in resets):.0f}, reset ms {np.mean(reset_ms):.2f}; "
          f"RSS MiB start {base:.0f}, before resets mean {np.mean([x[0] for x in resets]):.0f} max {max(x[0] for x in resets):.0f}, "
          f"after resets first {after[0]:.0f} mean {np.mean(after):.0f} last {after[-1]:.0f}, peak "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}; caps {last}", flush=True)
