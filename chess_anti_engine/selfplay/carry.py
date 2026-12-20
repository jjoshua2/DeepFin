"""Unfinished games that one finite ``play_batch`` call hands to the next.

A finite call normally deals ``target_games`` games and then plays with fewer and fewer boards until the longest one
ends. With a :class:`CarryOver` every slot is refilled until ``target_games`` games have FINISHED; the games still on
the boards are then left to the caller, and a later call takes them and plays them on, with its own net. No game is
dropped and no call waits for a long game.

A game carries all it needs to go on as if nothing had happened: its moves, the records of its plies (inputs, search
targets, root statistics), its random stream, its resign state. What it does not carry is search memory: a call starts
with an empty tree, so a collect that reuses trees between plies cannot carry games. With the same net, the same games
dealt in the same order play the same moves whether or not the calls are split. That is exact under the in-tree
repetition rule. Under ``any_twofold`` a search may read the value another search of the last few plies gave the same
position with the same history (until ``play_batch`` resets its tree), so a split can shift a search in a thousand.

Production's suspend and resume (``resume.py``) is a different contract: it may drop a game, rebuilds inputs and does
not keep root statistics, so the strict tablebase route refuses it.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numcodecs import Zstd

from chess_anti_engine.selfplay.resign import ResignTrigger
from chess_anti_engine.selfplay.state import _NetRecord
from chess_anti_engine.selfplay.stockfish_turn import flush_async_sf_labels_for_records

if TYPE_CHECKING:
    from chess_anti_engine.selfplay.state import SelfplayState


@dataclass
class CarryOver:
    """``taken``: the games a call starts with, in slot order; the first openings of its queue are theirs.
    ``left``: the games on its boards when it returns, in slot order (``save_game`` dicts)."""

    taken: Sequence[dict[str, Any]] = ()
    left: list[dict[str, Any]] = field(default_factory=list)


def require_carry_supported(carry: CarryOver, *, boards: int, game_rng_base: int | None, finite: bool, tree_reuse: bool,
                            stockfish_games: bool, resumable: bool) -> None:
    """Refuse a call whose games could not be carried whole."""
    if not finite or game_rng_base is None:
        raise ValueError("carried games need a finite play_batch with per-game RNG streams")
    if tree_reuse:
        raise ValueError("carried games need gumbel_tree_reuse off: a search tree is not carried")
    if stockfish_games or resumable:
        raise ValueError("carried games exclude Stockfish opponents, a move journal, forced prefixes and draining")
    if len(carry.taken) > int(boards):
        raise ValueError(f"{len(carry.taken)} carried games do not fit on {boards} boards")


def save_game(state: SelfplayState, i: int) -> dict[str, Any]:
    """Slot ``i``'s game as it stands, finished (but not yet delivered) or not."""
    assert state.starting_boards is not None
    records = state.samples_per_game[i]
    flush_async_sf_labels_for_records(state, records)  # a label still being computed belongs to its record
    resign = state.resign
    trigger = None if resign is None else resign.trigger[i]
    return {
        "index": int(state.slot_dole_index[i]), "start_fen": state.starting_boards[i].fen(),
        "start_ply": int(state.starting_ply_arr[i]), "opening_source": str(state.opening_source_arr[i]),
        "moves": [int(m) for m in state.move_idx_history[i]], "fen": state.cboards[i].fen(),
        "records": [{name: getattr(r, name) for name in _NetRecord.__slots__} for r in records],
        "rng": state.rng_for(i).bit_generator.state,
        "net_color": int(state.net_color_arr[i]), "selfplay": int(state.selfplay_arr[i]),
        "done": int(state.done_arr[i]), "tb_result": state.tb_result_arr[i],
        "tb_adjudicate": int(state.tb_adj_roll_arr[i]),
        "consecutive_low_winrate": int(state.consecutive_low_winrate[i]),
        "last_net_full": bool(state.last_net_full[i]), "force_full_next": bool(state.force_full_next[i]),
        "label_escalations": int(state.sf_label_escalations[i]),
        "resign": None if resign is None else {
            "config": asdict(resign.config), "streak": [int(n) for n in resign.streak[i]],
            "playthrough": bool(resign.playthrough[i]), "resigned": bool(resign.resigned[i]),
            "trigger": None if trigger is None else asdict(trigger)},
    }


def restore_game(state: SelfplayState, i: int, saved: dict[str, Any]) -> None:
    """Put a saved game into slot ``i``, which already holds the same game at its opening."""
    assert state.starting_boards is not None
    assert state.game_rngs is not None
    start = (state.starting_boards[i].fen(), int(state.starting_ply_arr[i]), str(state.opening_source_arr[i]))
    if start != (saved["start_fen"], saved["start_ply"], saved["opening_source"]):
        raise ValueError(f"slot {i} starts from {start}, its carried game from "
                         f"{(saved['start_fen'], saved['start_ply'], saved['opening_source'])}")
    resign, kept = state.resign, saved["resign"]
    if (None if resign is None else asdict(resign.config)) != (None if kept is None else kept["config"]):
        raise ValueError(f"slot {i}: the carried game was played under another resign rule")
    board = state.cboards[i]
    for move in saved["moves"]:
        board.push_index(int(move))
    if board.fen() != saved["fen"]:
        raise ValueError(f"slot {i}: the carried moves reach {board.fen()!r}, not {saved['fen']!r}")
    state.move_idx_history[i] = list(saved["moves"])
    records = []
    for values in saved["records"]:
        record = _NetRecord.__new__(_NetRecord)
        for name in _NetRecord.__slots__:
            setattr(record, name, values[name])
        records.append(record)
    state.samples_per_game[i] = records
    generator = np.random.default_rng(0)
    generator.bit_generator.state = saved["rng"]
    state.game_rngs[i] = generator
    state.net_color_arr[i], state.selfplay_arr[i] = saved["net_color"], saved["selfplay"]
    state.done_arr[i], state.tb_result_arr[i] = saved["done"], saved["tb_result"]
    state.tb_adj_roll_arr[i] = saved["tb_adjudicate"]
    state.consecutive_low_winrate[i] = saved["consecutive_low_winrate"]
    state.last_net_full[i], state.force_full_next[i] = saved["last_net_full"], saved["force_full_next"]
    state.sf_label_escalations[i] = saved["label_escalations"]
    if resign is not None and kept is not None:
        resign.streak[i] = list(kept["streak"])
        resign.playthrough[i], resign.resigned[i] = kept["playthrough"], kept["resigned"]
        resign.trigger[i] = None if kept["trigger"] is None else ResignTrigger(**kept["trigger"])


# ---- on disk: one .npz of plain arrays and a JSON description (no pickle). Every value comes back with the type and
# the bits it had; a value of any other kind is refused, so a new record field cannot be lost in silence. ------------

@cache
def _root_stats_type() -> type:
    """``RootSearchStats``, imported when first needed: ``play_batch`` must stay importable without the C search, which
    refuses at run time instead (tests/test_c_core_required.py)."""
    from chess_anti_engine.mcts.gumbel_c import RootSearchStats

    return RootSearchStats


def _encode(value: Any, arrays: list[np.ndarray]) -> Any:
    if isinstance(value, np.ndarray):
        arrays.append(value)
        return {"array": len(arrays) - 1}
    if isinstance(value, np.generic):  # before float: np.float64 is one
        return {"scalar": [value.dtype.str, value.item()]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, _root_stats_type()):
        return {"root": {f.name: _encode(getattr(value, f.name), arrays) for f in fields(value)}}
    if isinstance(value, dict):
        return {"dict": [[_encode(k, arrays), _encode(v, arrays)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return {type(value).__name__: [_encode(v, arrays) for v in value]}
    raise TypeError(f"a carried game holds a {type(value).__name__}, which has no stored form")


def _decode(value: Any, arrays: list[np.ndarray]) -> Any:
    if not isinstance(value, dict):
        return value
    ((kind, v),) = value.items()
    if kind == "array":
        return arrays[v]
    if kind == "scalar":
        return np.dtype(v[0]).type(v[1])
    if kind == "root":
        return _root_stats_type()(**{name: _decode(x, arrays) for name, x in v.items()})
    if kind == "dict":
        return {_decode(k, arrays): _decode(x, arrays) for k, x in v}
    return {"list": list, "tuple": tuple}[kind](_decode(x, arrays) for x in v)


def write_games(path: Path, games: Sequence[dict[str, Any]]) -> None:
    arrays: list[np.ndarray] = []
    text = json.dumps({"games": _encode(list(games), arrays), "arrays": [[a.dtype.str, a.shape] for a in arrays]})
    by_type: dict[str, list[np.ndarray]] = {}
    for a in arrays:
        by_type.setdefault(a.dtype.str, []).append(a.ravel())
    stored: dict[str, Any] = {"description": _packed(np.frombuffer(text.encode(), dtype=np.uint8))}
    for dtype, parts in by_type.items():
        values = np.concatenate(parts)
        step = _PACK_BYTES // values.itemsize
        stored.update({f"{dtype} {k // step}": _packed(values[k:k + step]) for k in range(0, values.size, step)})
    np.savez(path, **stored)


def read_games(path: Path) -> list[dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        packed = {name: z[name] for name in z.files}
    description = json.loads(_unpacked(packed.pop("description"), "|u1").tobytes().decode())
    parts: dict[str, list[np.ndarray]] = {dtype: [np.empty(0, dtype)] for dtype, _ in description["arrays"]}
    for name, data in packed.items():  # in the order written
        dtype = name.split(" ")[0]
        parts[dtype].append(_unpacked(data, dtype))
    values = {dtype: np.concatenate(p) for dtype, p in parts.items()}
    arrays, at = [], dict.fromkeys(values, 0)
    for dtype, shape in description["arrays"]:
        n = int(np.prod(shape, dtype=np.int64))
        arrays.append(values[dtype][at[dtype]:at[dtype] + n].reshape(shape).copy())
        at[dtype] += n
    if any(at[t] != v.size for t, v in values.items()):
        raise ValueError(f"{path}: its arrays do not match its description")
    return _decode(description["games"], arrays)


_PACK_BYTES = 1 << 30  # numcodecs takes less than 2 GiB at once


def _packed(values: np.ndarray) -> np.ndarray:
    """Not Blosc: with several threads its bytes differ from run to run, and the file's digest is sealed."""
    return np.frombuffer(Zstd(level=1).encode(values), dtype=np.uint8)


def _unpacked(data: np.ndarray, dtype: str) -> np.ndarray:
    return np.frombuffer(Zstd().decode(data), dtype=dtype)
