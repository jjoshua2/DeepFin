"""One chunk of a BT4 node-odds match: our net through the ARENA's search vs lc0 + BT4 at fixed nodes.

Generalises the 2026-11-21 node-odds bank script (``rl-claude-20261119/bt4-node-odds/scripts/node_odds_match.py``)
to any checkpoint, a pair range of the opening file, a game-end draw rule, and a stub-able lc0 command. Our side
plays exactly as ``scripts/arena_standard.py --mode matched_sims`` plays one side: ``pick_moves_for_boards`` with
``mcts_type="gumbel"``, the ``--search-shape training`` SideSearch, temperature 0.1, no Gumbel noise, a cold tree per
move, one long-lived evaluator (``build_arena_evaluator``), and the strict rule50-aware Syzygy probe in search with
the game's draw rule. The loop is a copy of ``play_paired_games_matched_sims`` with the reference seat replaced by
lc0:

* every ply, every unfinished game is first checked for a game end under ``--draw-rule``
  (``is_game_over_for_rule``), then adjudicated by the arena's rule50-aware Syzygy rule
  (``rule50_match_result``, <= 6 men), whichever side is to move, so adjudication is symmetric;
* games where we are to move are searched in one batch; games where lc0 is to move go to a pool of K lc0
  processes, one cold search per move (``ucinewgame``, ``position fen <opening root> moves <...>``,
  ``go nodes N``). The two disjoint sets run concurrently, which cannot change any move;
* an illegal lc0 bestmove aborts the chunk (never a substituted move);
* a game unresolved at ``--max-plies`` is recorded with result ``*`` and is not scored.

A chunk is the unit of resume. Its four output files are write-once and ``summary_<label>.json`` is written
last: a chunk without a summary is PARTIAL, and its finished games must never be mixed with a replay (the
launcher moves the whole chunk aside and replays it from the first game).

Our move-sampling RNG is ``np.random.default_rng([seed, pair_offset])``: two legs that play the same chunk
consume the same seed stream.

**Our search knobs.** ``--gumbel k=v,...`` layers per-knob overrides on the training shape with the arena's own
``apply_search_overrides`` (the parser behind ``arena_standard.py --cand-gumbel``), so a loop whose arenas pass
``--cand-gumbel c_scale=1.0,...`` is played with the same realised search here. The realised side
(``SideSearch.as_record()``, the dict an arena banks as ``search_candidate``) is written to the settings file.

**Any UCI opponent.** The opponent seat is any UCI engine that answers ``go nodes N``. Without ``--engine-option``
it is lc0 with ``Threads=1, NNCacheSize=0, Backend=--lc0-backend`` (the BT4 legs). With one or more
``--engine-option Name=Value`` those options REPLACE the lc0 defaults (e.g. Stockfish: ``Threads=1 Hash=16
SyzygyPath=...``) and ``--lc0-backend`` is refused. Every requested option must be one the engine advertises in its
``uci`` reply: an engine silently ignores an unknown ``setoption``, so the start refuses instead. The ``id`` lines
of the reply are written to the settings file.

usage: bt4_node_odds_match.py --checkpoint CKPT --checkpoint-sha256 SHA --openings eval.jsonl
           --openings-sha256 SHA --pair-offset 0 --pairs 200 --out-dir DIR --label L
           [--sims 64] [--lc0-nodes 1] [--seed S] [--draw-rule threefold] [--device cuda]
           [--gumbel k=v,...] [--engine-option Name=Value ...] [--opponent-name NAME]
Run from the repo root with PYTHONPATH=. (arena helpers are imported from scripts/arena_standard.py).
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np

TEMPERATURE = 0.1
TB_MAX = 6
RESULT_POINTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_openings(path: Path, offset: int, pairs: int) -> list[tuple[int, str, chess.Board]]:
    """Rows ``[offset, offset + pairs)`` of a simple-RL opening file, as (row index, id, board).

    The row index is the pair id, so a pair means the same opening in every leg and every generation.
    """
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    chosen = rows[offset:offset + pairs]
    if len(chosen) != pairs:
        raise SystemExit(f"{path} has {len(rows)} rows; rows [{offset}, {offset + pairs}) are not all there")
    out = []
    for k, row in enumerate(chosen):
        fen, moves = (part.strip() for part in row["line"].split("|"))
        board = chess.Board(fen)
        for uci in moves.split():
            board.push_uci(uci)
        out.append((offset + k, str(row["id"]), board))
    return out


def our_score(result: str, we_are_white: bool) -> float | None:
    """Our points for a finished game, None for an unresolved one (``*``)."""
    if result not in RESULT_POINTS:
        return None
    points = RESULT_POINTS[result]
    return points if we_are_white else 1.0 - points


def chunk_rng(seed: int, pair_offset: int) -> np.random.Generator:
    """The same stream for every leg that plays this chunk."""
    return np.random.default_rng([int(seed), int(pair_offset)])


# ---------------------------------------------------------------------------------------------------- lc0 pool
CPU_LC0_BACKENDS = frozenset({"eigen", "blas", "dnnl", "onednn", "onnx-cpu"})  # every other backend uses the GPU
_CHILDREN: list[subprocess.Popen[str]] = []


def _reap_children() -> None:
    """Quit, then kill, every lc0 started here: none may be left holding the GPU."""
    for child in _CHILDREN:
        if child.poll() is None and child.stdin is not None:
            try:
                child.stdin.write("quit\n")
                child.stdin.flush()
            except (OSError, ValueError):
                pass
    deadline = time.time() + 5
    for child in _CHILDREN:
        try:
            child.wait(timeout=max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            pass
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except OSError:
                child.kill()


def _on_signal(signum: int, _frame: object) -> None:
    _reap_children()
    sys.exit(128 + signum)


class Lc0:
    """One lc0 process; each search is a cold one (``ucinewgame`` first)."""

    def __init__(self, cmd: Sequence[str], options: Sequence[tuple[str, str]], nodes: int) -> None:
        self.proc = subprocess.Popen(
            list(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True,  # own group: killpg reaches an exec'd lc0
        )
        _CHILDREN.append(self.proc)
        self.lines: list[str] = []
        self._q: queue.Queue[str | None] = queue.Queue()  # None = lc0's stdout closed (it exited)
        threading.Thread(target=self._read, daemon=True).start()
        self.send("uci")
        self.wait("uciok", 300)
        advertised = advertised_options(self.lines)
        unknown = [name for name, _ in options if name.lower() not in advertised]
        if unknown:
            # A UCI engine answers an unknown setoption with at most an info line and plays on without it.
            raise RuntimeError(f"engine {list(cmd)} does not advertise option(s) {unknown}; refusing rather than "
                               f"playing with them silently ignored (advertised: {sorted(advertised)})")
        specs = advertised_option_specs(self.lines)
        bad = [problem for name, value in options if (problem := option_value_problem(name, value, specs))]
        if bad:
            # An out-of-range spin is clamped by the engine and an unknown combo/check value ignored, silently.
            raise RuntimeError(f"engine {list(cmd)} would not apply option value(s): {bad}")
        for name, value in options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.wait("readyok", 600)
        self.search("position startpos", nodes)  # throwaway warm-up (backend init, TB load); not recorded

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._q.put(line.rstrip("\n"))
        self._q.put(None)

    def _next(self, timeout: float) -> str:
        """The next lc0 line; raises at once if lc0 has exited, so no search thread outlives the engine
        (a stop that reaps lc0 must not leave a worker blocked for the full timeout, holding the model)."""
        line = self._q.get(timeout=timeout)
        if line is None:
            self._q.put(None)
            raise RuntimeError(f"lc0 exited (pid {self.proc.pid}, rc {self.proc.poll()})")
        return line

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def wait(self, token: str, timeout: float) -> str:
        start = time.time()
        while True:
            line = self._next(max(0.1, timeout - (time.time() - start)))
            self.lines.append(line)
            if line.startswith(token):
                return line

    def search(self, position: str, nodes: int) -> tuple[str, str | None]:
        self.send("ucinewgame")
        self.send("isready")
        self.wait("readyok", 120)
        self.send(position)
        self.send(f"go nodes {nodes}")
        last_info = None
        while True:
            line = self._next(600)
            if line.startswith("info") and " nodes " in line:
                last_info = line
            if line.startswith("bestmove"):
                return line.split()[1], last_info


def advertised_options(lines: Sequence[str]) -> set[str]:
    """Lower-cased option names from a ``uci`` reply (``option name <Name, may have spaces> type ...``)."""
    out = set()
    for line in lines:
        if line.startswith("option name ") and " type " in line:
            out.add(line[len("option name "):line.index(" type ")].strip().lower())
    return out


def advertised_option_specs(lines: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Lower-cased option name -> {"type", "min", "max", "vars"} from a ``uci`` reply."""
    out: dict[str, dict[str, Any]] = {}
    for line in lines:
        if not (line.startswith("option name ") and " type " in line):
            continue
        name = line[len("option name "):line.index(" type ")].strip().lower()
        rest = line[line.index(" type ") + len(" type "):].split(" var ")
        words = rest[0].split()
        spec: dict[str, Any] = {"type": words[0] if words else "", "min": None, "max": None,
                                "vars": [v.strip() for v in rest[1:]]}
        for key in ("min", "max"):
            if key in words[:-1]:
                try:
                    spec[key] = int(words[words.index(key) + 1])
                except ValueError:
                    pass
        out[name] = spec
    return out


def option_value_problem(name: str, value: str, specs: dict[str, dict[str, Any]]) -> str | None:
    """Why the engine would not apply ``value`` as given (clamp, ignore), or None. Checks spin range, check values
    spelled exactly ``true``/``false`` and combo values spelled exactly as advertised (Stockfish's setter keeps the
    previous setting for any other spelling, e.g. ``TRUE``); string and button options take any value."""
    spec = specs.get(name.lower())
    if spec is None:
        return f"{name}: not advertised"
    kind = spec["type"]
    if kind == "spin":
        try:
            v = int(value)
        except ValueError:
            return f"{name}={value!r}: not an integer (spin)"
        if (spec["min"] is not None and v < spec["min"]) or (spec["max"] is not None and v > spec["max"]):
            return f"{name}={v}: outside the advertised [{spec['min']}, {spec['max']}] (the engine would clamp it)"
    elif kind == "check" and value not in ("true", "false"):
        return f"{name}={value!r}: a check option takes true or false, spelled exactly so"
    elif kind == "combo" and spec["vars"] and value not in spec["vars"]:
        return f"{name}={value!r}: not one of the advertised values {spec['vars']}"
    return None


def parse_engine_options(specs: Sequence[str]) -> list[tuple[str, str]]:
    """``Name=Value`` strings -> (name, value) pairs, in order; a name may contain spaces, a value may be empty.

    A name given twice (case-insensitively, as UCI matches names) is refused: the engine applies the LAST value,
    so anything reading the list (the GPU gate's Backend, the settings file) could disagree with what it plays."""
    out = []
    seen: set[str] = set()
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep or not name.strip():
            raise SystemExit(f"--engine-option expects Name=Value, got {spec!r}")
        if name.strip().lower() in seen:
            raise SystemExit(f"--engine-option {name.strip()!r} is given more than once (names are case-insensitive)")
        seen.add(name.strip().lower())
        out.append((name.strip(), value.strip()))
    return out


def refuse_match_owned_gumbel_keys(spec: str | None) -> None:
    """--gumbel may not set what the match owns (sims, temperature, root noise) or what the checkpoint owns
    (encodings): pick_moves_for_boards applies the overrides LAST, so such a key would beat --sims etc. while the
    settings file and every game row recorded the flag values. Refused here only; arena_standard's --cand-gumbel
    parser is shared with banked launchers and is left as it is."""
    from scripts.arena_standard import ARENA_OWNED_GUMBEL_FIELDS, CHECKPOINT_OWNED_GUMBEL_FIELDS

    owned = ARENA_OWNED_GUMBEL_FIELDS | CHECKPOINT_OWNED_GUMBEL_FIELDS
    keys = [part.split("=", 1)[0].strip() for part in (spec or "").split(",") if part.strip()]
    hit = sorted(k for k in keys if k in owned)
    if hit:
        raise SystemExit(f"--gumbel may not set {hit}: the match owns sims/temperature/noise (--sims, temperature "
                         f"{TEMPERATURE}, no noise) and the checkpoint owns its encodings")


def opponent_options(args: argparse.Namespace) -> tuple[list[tuple[str, str]], bool]:
    """The opponent's UCI options and whether it may use the GPU.

    No ``--engine-option``: lc0's options with ``--lc0-backend`` (default cuda-auto); GPU unless the backend is a
    CPU one. With ``--engine-option``: exactly those options; ``--lc0-backend`` is refused (it would be ignored), and
    the opponent counts as a GPU user unless it is given a CPU ``Backend`` option, because nothing else says where an
    arbitrary engine runs.
    """
    if args.engine_option:
        if args.lc0_backend is not None:
            raise SystemExit("--lc0-backend is not applied when --engine-option replaces the lc0 options; "
                             "pass the backend as --engine-option Backend=... instead")
        opts = parse_engine_options(args.engine_option)
        backend = next((v for n, v in opts if n.lower() == "backend"), None)   # names are unique (refused twice)
        return opts, backend is None or backend.lower() not in CPU_LC0_BACKENDS
    backend = args.lc0_backend or "cuda-auto"
    return [("Threads", "1"), ("NNCacheSize", "0"), ("Backend", backend)], backend not in CPU_LC0_BACKENDS


# Free GPU memory the games need beside a foreign job when only our net is on the card. Never measured for this script. Two
# larger nets in the arena, with the same evaluator (4,096 rows, CUDA graphs, 256 simulations), peaked at 8,344 MiB
# on the whole card, the desktop included (run G1c, 2026-12-06); 4 GiB on top.
SHARED_NEED_MIB = 12_440
SHARED_ROWS_MAX = 4096  # the evaluator rows of that measurement: a wider one needs more memory than was asked for


def shared_need_mib(args: argparse.Namespace) -> int | None:
    """What ``--share-gpu`` asks the launch gate for. The opponent must be Stockfish: any other engine may put a net on the
    card, whose size this script cannot know (BT4 with 8 processes: 30,737 MiB on the whole card)."""
    if not args.share_gpu:
        return None
    if not args.engine_option or args.lc0_weights is not None or not Path(shlex.split(args.lc0_cmd)[0]).name.startswith("stockfish"):
        raise SystemExit("--share-gpu is for games against Stockfish (--lc0-cmd .../stockfish with --engine-option)")
    if args.eval_max_batch > SHARED_ROWS_MAX:
        raise SystemExit(f"--share-gpu is for --eval-max-batch up to {SHARED_ROWS_MAX}: the memory it asks for was measured with that")
    return SHARED_NEED_MIB


def opponent_name(args: argparse.Namespace) -> str:
    return args.opponent_name or f"BT4_n{args.lc0_nodes}"


def reported_nodes(info: str | None) -> int | None:
    if not info:
        return None
    tokens = info.split()
    return int(tokens[tokens.index("nodes") + 1]) if "nodes" in tokens else None


# ---------------------------------------------------------------------------------------------------- main
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from chess_anti_engine.utils.claimable_outcome import DEFAULT_DRAW_RULE, DRAW_RULES
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True, help="refuses a checkpoint with another sha256")
    ap.add_argument("--openings", type=Path, required=True, help="simple-RL opening file (jsonl, 'line' field)")
    ap.add_argument("--openings-sha256", required=True)
    ap.add_argument("--pair-offset", type=int, required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--overlap-cohorts", type=int, default=1,
                    help="Fixed pair-aligned cohorts that advance independently (experimental)")
    ap.add_argument("--serial-cohorts", action="store_true",
                    help="Use the same cohort partition and seeds without cohort overlap (control)")
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--lc0-nodes", type=int, default=1)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--draw-rule", choices=DRAW_RULES, default=DEFAULT_DRAW_RULE)
    ap.add_argument("--max-plies", type=int, default=600, help="game plies after the opening")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lc0-cmd", required=True,
                    help="lc0 command line (shell-split), e.g. the CUDA build's lc0_tb.sh (BT4 + Syzygy)")
    ap.add_argument("--lc0-backend", default=None,
                    help="lc0 Backend option (default cuda-auto); refused with --engine-option")
    ap.add_argument("--lc0-procs", type=int, default=8)
    ap.add_argument("--lc0-binary", type=Path, default=None,
                    help="recorded with its sha256 (default: 'lc0' next to --lc0-cmd; with --engine-option, the "
                         "command's own first word)")
    ap.add_argument("--lc0-weights", type=Path, default=None,
                    help="recorded with its sha256 (the weights the lc0 command loads; omit for an engine with "
                         "built-in weights)")
    ap.add_argument("--engine-option", action="append", default=[], metavar="NAME=VALUE",
                    help="UCI option for the opponent (repeatable). Given at all, these REPLACE the lc0 defaults "
                         "(Threads=1, NNCacheSize=0, Backend); each must be advertised by the engine")
    ap.add_argument("--opponent-name", default=None, help="opponent's PGN name (default BT4_n<nodes>)")
    ap.add_argument("--pgn-event", default="bt4-node-odds", help="PGN Event prefix (the label is appended)")
    ap.add_argument("--gumbel", default=None, metavar="k=v,...",
                    help="our side's GumbelConfig overrides on the training shape, parsed exactly as "
                         "arena_standard.py --cand-gumbel (e.g. c_scale=1.0,c_visit=50,topk=16)")
    ap.add_argument("--syzygy", required=True, help="Syzygy path(s), colon-separated (the production pair)")
    ap.add_argument("--search-heads-only", action="store_true",
                    help="compute only policy_own and wdl for our search (incompatible with volatility)")
    ap.add_argument("--eval-max-batch", type=int, default=4096)
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--share-gpu", action="store_true",
                    help="start beside foreign GPU jobs while the owner allows it (docs/operations.md 'GPU launch gate'); "
                         "only against Stockfish")
    add_allow_busy_gpu_argument(ap)
    return ap.parse_args(argv)


def drive_cohorts(cohorts):
    """Advance each cohort at most once in a pass; wait only when none are ready."""
    pending = dict.fromkeys(cohorts, ())
    while pending:
        advanced = False
        for cohort, futures in list(pending.items()):
            if not all(f.done() for f in futures):
                continue
            advanced = True
            try:
                pending[cohort] = next(cohort)
            except StopIteration:
                del pending[cohort]
        if not advanced:
            unfinished = {f for futures in pending.values() for f in futures if not f.done()}
            if unfinished:
                wait(unfinished, return_when=FIRST_COMPLETED)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.serial_cohorts and args.overlap_cohorts == 1:
        raise SystemExit("--serial-cohorts requires multiple cohorts")
    if not 1 <= args.overlap_cohorts <= args.pairs:
        raise SystemExit("--overlap-cohorts must be between 1 and --pairs")
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    # --device is only our model: lc0 on a GPU backend needs the card too, so the CPU short-cut applies only
    # when both sides are CPU.
    lc0_opts, opponent_gpu = opponent_options(args)
    gate_device = "cuda" if opponent_gpu else args.device
    admission = require_gpu_idle("bt4_node_odds_match", allow_reason=args.allow_busy_gpu, device=gate_device,
                                 shared_need_mib=shared_need_mib(args))
    from scripts.arena_standard import (
        _searches_on_python_path,
        apply_search_overrides,
        overrides_with_volatility,
        resolve_search_shape,
    )

    # Before any output file or model load, so a bad --gumbel costs nothing. The arena's own parser.
    refuse_match_owned_gumbel_keys(args.gumbel)
    side = apply_search_overrides(resolve_search_shape("training"), spec=args.gumbel)
    overrides = overrides_with_volatility(side, {})
    if "q_spread_floor" not in [part.split("=", 1)[0].strip() for part in (args.gumbel or "").split(",")]:
        # Not refused: the registered commands of the panels before run VO, and VO's `stock` one, do not name it.
        print(f"[search] --gumbel names no q_spread_floor: our side plays at the training shape's "
              f"{overrides['q_spread_floor']!r} (1e-08 is the old min-max Q scale; the scratch loop's runs default to "
              "2.0)", file=sys.stderr, flush=True)
    volatility = _searches_on_python_path(overrides)
    if args.search_heads_only and volatility:
        raise SystemExit("--search-heads-only cannot serve a volatility search")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    p_games, p_pgn = out / f"games_{args.label}.jsonl", out / f"{args.label}.pgn"
    p_sum, p_set = out / f"summary_{args.label}.json", out / f"settings_{args.label}.json"
    for p in (p_games, p_pgn, p_sum, p_set):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p} (a chunk is write-once)")
    if sha256_file(args.checkpoint) != args.checkpoint_sha256:
        raise SystemExit(f"{args.checkpoint}: sha256 is not {args.checkpoint_sha256}")
    if sha256_file(args.openings) != args.openings_sha256:
        raise SystemExit(f"{args.openings}: sha256 is not {args.openings_sha256}")
    openings = load_openings(args.openings, args.pair_offset, args.pairs)

    import torch

    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    from chess_anti_engine.selfplay.match import apply_actions_to_boards, pick_moves_for_boards
    from chess_anti_engine.tablebase import SyzygyProbe, open_strict_match_tablebase, rule50_match_result
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint
    from chess_anti_engine.utils.claimable_outcome import is_game_over_for_rule, result_for_rule
    from scripts.arena_standard import (
        _opening_history,
        build_arena_evaluator,
    )

    atexit.register(_reap_children)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, _on_signal)
    lc0_cmd = shlex.split(args.lc0_cmd)
    pool: queue.Queue[Lc0] = queue.Queue()
    with ThreadPoolExecutor(args.lc0_procs) as ex:
        engines = list(ex.map(lambda _i: Lc0(lc0_cmd, lc0_opts, args.lc0_nodes), range(args.lc0_procs)))
    for eng in engines:
        pool.put(eng)
    tb_lines = sorted({ln for ln in engines[0].lines if "yzygy" in ln or "ablebase" in ln})
    id_lines = [ln for ln in engines[0].lines if ln.startswith("id ")]

    def lc0_move(board: chess.Board) -> tuple[chess.Move, int | None]:
        root, moves = _opening_history(board)
        position = f"position fen {root}" + (" moves " + " ".join(moves) if moves else "")
        eng = pool.get()
        try:
            best, info = eng.search(position, args.lc0_nodes)
        finally:
            pool.put(eng)
        move = chess.Move.from_uci(best)
        if move not in board.legal_moves:
            raise RuntimeError(f"lc0 illegal bestmove {best} at {board.fen()}")
        return move, reported_nodes(info)

    model = load_model_from_checkpoint(str(args.checkpoint), device=args.device)
    if args.search_heads_only:
        from chess_anti_engine.uci.model_loader import enable_search_heads_only

        enable_search_heads_only(model, volatility=volatility)
    evaluator = build_arena_evaluator(
        model, device=args.device, max_batch=args.eval_max_batch,
        cuda_graphs=args.device.startswith("cuda") and not args.no_cuda_graphs,
    )
    if args.search_heads_only and getattr(evaluator.model, "_inference_only", False) is not True:
        raise ValueError("match evaluator did not enable --search-heads-only")
    syz_tb = open_strict_match_tablebase(args.syzygy, max_pieces=TB_MAX)
    tb_probe = SyzygyProbe(args.syzygy, max_pieces=TB_MAX, rule50_aware=True, tablebase=syz_tb,
                           draw_rule=args.draw_rule)
    rng = chunk_rng(args.seed, args.pair_offset)
    if args.lc0_binary is not None:
        lc0_binary = args.lc0_binary
    else:
        # the file Popen executes: a bare name is found on PATH, not under the current directory
        exe = Path(shutil.which(lc0_cmd[0]) or lc0_cmd[0]).resolve()
        lc0_binary = exe if args.engine_option else exe.parent / "lc0"
    settings: dict[str, Any] = {
        "label": args.label,
        "ours": {
            "checkpoint": str(args.checkpoint), "sha256": args.checkpoint_sha256, "sims": args.sims,
            "mode": "arena matched_sims side", "search_shape": "training", "gumbel": overrides,
            **({"search_heads_only_realised": True} if args.search_heads_only else {}),
            "gumbel_spec": args.gumbel, "search": side.as_record(),
            "vloss_weight": side.vloss_weight, "target_batch": side.target_batch, "tree_reuse": side.tree_reuse,
            "temperature": TEMPERATURE, "gumbel_add_noise": False, "seed": args.seed,
            "rng": f"default_rng([{args.seed}, {args.pair_offset}])", "eval_max_batch": args.eval_max_batch,
            "cuda_graphs": args.device.startswith("cuda") and not args.no_cuda_graphs, "device": args.device,
            "syzygy": args.syzygy, "tb_max_pieces": TB_MAX,
        },
        "lc0": {
            "cmd": lc0_cmd, "binary": str(lc0_binary),
            "binary_sha256": sha256_file(lc0_binary) if lc0_binary.exists() else None,
            "weights": None if args.lc0_weights is None else str(args.lc0_weights),
            "weights_sha256": (sha256_file(args.lc0_weights)
                               if args.lc0_weights is not None and args.lc0_weights.exists() else None),
            "options": lc0_opts, "options_source": "--engine-option" if args.engine_option else "lc0 defaults",
            "go": f"go nodes {args.lc0_nodes}",
            "per_move": "ucinewgame + position fen <root> moves <...>", "procs": args.lc0_procs,
            "tb_lines": tb_lines, "id": id_lines, "name": opponent_name(args),
        },
        "openings": {"file": str(args.openings), "sha256": args.openings_sha256, "pair_offset": args.pair_offset,
                     "pairs": args.pairs, "ids": [oid for _, oid, _ in openings]},
        "draw_rule": args.draw_rule, "max_plies": args.max_plies,
        "adjudication": "is_game_over_for_rule, then rule50_match_result <= 6 men; both sides, every ply",
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                   check=False).stdout.strip(),
        "python": sys.executable, "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        # Only in a chunk that started beside a foreign GPU job: what the gate saw. Its clock times are not comparable.
        **({"gpu": {"status": admission.status, **admission.readings}} if admission.shared else {}),
    }
    if args.overlap_cohorts > 1:
        settings["overlap_cohorts"] = args.overlap_cohorts
        settings["serial_cohorts"] = args.serial_cohorts
        settings["ours"]["rng"] = "default_rng([seed, pair_offset, cohort_start_pair])"
        settings["timing_note"] = "lc0_wall_s sums cohort intervals; concurrent intervals can overlap"
    with open(p_set, "x", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=1)

    boards: list[chess.Board] = []
    we_white: list[bool] = []
    pair_of: list[int] = []
    open_id: list[str] = []
    starts: list[int] = []
    for pair_id, oid, board in openings:
        for white in (True, False):
            boards.append(board.copy())
            we_white.append(white)
            pair_of.append(pair_id)
            open_id.append(oid)
            starts.append(len(board.move_stack))
    g = len(boards)
    done = [False] * g
    result: list[str] = ["*"] * g
    term: list[str] = [""] * g
    lc0_nodes: list[list[int | None]] = [[] for _ in range(g)]
    t0 = time.time()
    timers = {"ours": 0.0, "lc0": 0.0}
    fg = open(p_games, "x", encoding="utf-8")  # noqa: SIM115 (appended as games finish, closed below)

    def finish(i: int, res: str, why: str) -> None:
        done[i], result[i], term[i] = True, res, why
        moves = [m.uci() for m in boards[i].move_stack[starts[i]:]]
        root, opening_uci = _opening_history(boards[i])
        fg.write(json.dumps({
            "label": args.label, "pair_id": pair_of[i], "half": i % 2, "opening_id": open_id[i],
            "we_are_white": we_white[i], "opening_root_fen": root, "opening_uci": list(opening_uci[:starts[i]]),
            "moves": moves, "plies": len(moves), "result": res, "termination": why,
            "our_score": our_score(res, we_white[i]), "sims": args.sims, "lc0_nodes": args.lc0_nodes,
            "draw_rule": args.draw_rule, "lc0_reported_nodes": lc0_nodes[i], "t": round(time.time() - t0, 1),
        }) + "\n")
        fg.flush()

    lc0_ex = ThreadPoolExecutor(args.lc0_procs)
    def play_cohort(indices: range, rng: np.random.Generator):
        for ply in range(args.max_plies + 1):
            for i in indices:
                if done[i]:
                    continue
                if is_game_over_for_rule(boards[i], args.draw_rule):
                    finish(i, result_for_rule(boards[i], args.draw_rule), "rules")
                    continue
                tb_res = rule50_match_result(boards[i], syz_tb, max_pieces=TB_MAX, draw_rule=args.draw_rule)
                if tb_res is not None:
                    finish(i, tb_res, "syzygy")
            active = [i for i in indices if not done[i]]
            if not active:
                break
            if ply == args.max_plies:
                for i in active:
                    finish(i, "*", "max_plies")
                break
            ours = [i for i in active if (boards[i].turn == chess.WHITE) == we_white[i]]
            theirs = [i for i in active if (boards[i].turn == chess.WHITE) != we_white[i]]
            ta = time.time()
            futures = {i: lc0_ex.submit(lc0_move, boards[i]) for i in theirs}
            actions: list[int] = []
            if ours:
                tb = time.time()
                actions = pick_moves_for_boards(
                    model, [boards[i] for i in ours], device=args.device, rng=rng, mcts_type="gumbel",
                    mcts_simulations=args.sims, temperature=TEMPERATURE, gumbel_add_noise=False,
                    gumbel_overrides=overrides, gumbel_vloss_weight=side.vloss_weight,
                    gumbel_target_batch=side.target_batch, evaluator=evaluator, tb_probe=tb_probe,
                )
                timers["ours"] += time.time() - tb
            yield tuple(futures.values())
            replies = {i: f.result() for i, f in futures.items()}
            timers["lc0"] += time.time() - ta
            if ours:
                apply_actions_to_boards(boards, ours, actions, strict=True)
            for i, (move, nodes) in replies.items():
                boards[i].push(move)
                lc0_nodes[i].append(nodes)
            if ply % 20 == 0:
                print(f"ply {ply}: {len(indices) - len(active)}/{len(indices)} finished, {time.time() - t0:.0f}s "
                      f"(ours {timers['ours']:.0f}s, lc0+overlap {timers['lc0']:.0f}s)", flush=True)

    if args.overlap_cohorts == 1:
        for _ in play_cohort(range(g), rng):
            # Resuming immediately retains the legacy global barrier.
            pass
    else:
        cohorts = []
        for j in range(args.overlap_cohorts):
            lo = args.pairs * j // args.overlap_cohorts
            hi = args.pairs * (j + 1) // args.overlap_cohorts
            cohort_rng = np.random.default_rng([args.seed, args.pair_offset, lo])
            cohorts.append(play_cohort(range(2 * lo, 2 * hi), cohort_rng))
        if args.serial_cohorts:
            for cohort in cohorts:
                for _ in cohort:
                    pass
        else:
            drive_cohorts(cohorts)
    fg.close()
    lc0_ex.shutdown()
    _reap_children()
    syz_tb.close()

    with open(p_pgn, "x", encoding="utf-8") as fp:
        for i in range(g):
            game = chess.pgn.Game()
            root, opening_uci = _opening_history(boards[i])
            game.setup(chess.Board(root))
            node: chess.pgn.GameNode = game
            for uci in opening_uci:
                node = node.add_variation(chess.Move.from_uci(uci))
            us, them = f"{args.label}_s{args.sims}", opponent_name(args)
            game.headers.update({
                "Event": f"{args.pgn_event} {args.label}", "White": us if we_white[i] else them,
                "Black": them if we_white[i] else us, "Result": result[i], "PairId": str(pair_of[i]),
                "PairHalf": str(i % 2), "OpeningId": open_id[i], "Termination": term[i],
                "OpeningPlies": str(starts[i]), "DrawRule": args.draw_rule,
            })
            fp.write(str(game) + "\n\n")
    scores = [our_score(result[i], we_white[i]) for i in range(g)]
    finished = [s for s in scores if s is not None]
    summary = {
        "label": args.label, "games": g, "finished": len(finished), "unresolved_max_plies": g - len(finished),
        "score": float(np.mean(finished)) if finished else None,
        "W": sum(s == 1.0 for s in finished), "D": sum(s == 0.5 for s in finished),
        "L": sum(s == 0.0 for s in finished), "terminations": {t: term.count(t) for t in sorted(set(term))},
        "pair_offset": args.pair_offset, "pairs": args.pairs, "checkpoint_sha256": args.checkpoint_sha256,
        "wall_s": round(time.time() - t0, 1), "ours_search_s": round(timers["ours"], 1),
        "lc0_wall_s": round(timers["lc0"], 1),
    }
    with open(p_sum, "x", encoding="utf-8") as fh:  # LAST: its presence marks the chunk complete
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
