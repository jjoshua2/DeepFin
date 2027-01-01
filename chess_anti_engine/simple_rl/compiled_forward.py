"""The collect's compiled forward (``--forward-form lean16_compiled``): ``model/fast_forward.py``, compiled by torch with
one program for each of a few batch sizes. Record: docs/experiments/2026-12-24-compiled-forward.md.

**Nothing falls back.** Whatever would let the net run uncompiled, or compiled for a size that nobody planned, ends the
process: a break in the graph, torch's switch-off variables, one program too many (torch's own limit is 8 and then
silent), a batch size outside the list. ``start`` runs every size before the first game and compares its answers with the
exact network's; ``finish`` counts the programs again after the last one.

**The programs on disk** are kept in ``<run>/forward-cache`` from generation to generation: they depend on the code and
the versions, not on the weights, so a new net finds them. The folder is filled by one process before any game is played
and used only if that process finished (``FILLED`` is written last). It is thrown away whole and filled again when

- the fill did not finish, or a player without compile helpers did not find a program in it or could not run one (``only_from``),
- a file of torch's or triton's part is gone, or is not the one that was there after the fill (``FILLED`` lists them with their digests),
- torch, its CUDA version, Python or the network's code is another one than at the fill,
- it has grown over ``LIMIT_BYTES``.

It belongs to nets that are fed in one form. A player whose net is fed in the other (``--packed-input``) does not throw it away but ends: others may share it.

torch itself looks a program up by its content, so a stale one is never run. But neither torch nor triton sees that a file is torn:
the process that loads it ends, by an error or by a signal, and so would every later one that finds the same folder.

The links of a line may share one folder (``programs`` in a link's permit, scripts/run_control.py): then ``<run>/forward-cache`` is a
symbolic link to it, and the same rule holds for all of them."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import threading
import time
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np

from chess_anti_engine.weights_generation import weights_changed

#: The settings ``CollectSettings.forward_form`` knows: the loaded net as it is, and this module's.
MODULE, LEAN16_COMPILED = "module", "lean16_compiled"
FORMS = (MODULE, LEAN16_COMPILED)
#: Batch sizes with a program each. A batch is rounded up to the next one.
SIZES = (64, 96, 128, 170, 256, 340, 512)
#: How far the answers may be from the exact network's, as means over the positions: half the summed difference of the
#: moves' probabilities, and the difference of W - L. The limits of the test; today's forward is at 0.0063 and 0.0043.
PRIOR_MEAN, VALUE_MEAN = 0.010, 0.006
CHECK_POSITIONS = 512

#: How many processes torch may compile with. Above 1 it starts one helper with that many workers (32 on a machine with as many processors) in
#: every process that takes up its first compiled net, also when each program is found on disk.
THREADS = "TORCHINDUCTOR_COMPILE_THREADS"

CACHE, FILLED = "forward-cache", "filled.json"
#: In a folder of programs for nets that are fed packed rows, from before the first program on. A folder without it is one for planes, as every one was.
PACKED_MARK = "packed-input.json"
#: The parts of the folder that no player changes once it is filled. The driver writes in its own (``cuda``) whenever it likes.
KEPT = ("inductor", "triton")
#: Of the folder. The driver's own part keeps itself below ``DRIVER_BYTES``; the test's was 0.6 GB for all its arms.
LIMIT_BYTES, DRIVER_BYTES = 2 << 30, 1 << 30


class NotCompiled(RuntimeError):
    """The forward would run, or has run, other than as the planned programs."""


# ---------------------------------------------------------------- the programs on disk

def cache_key() -> dict[str, str]:
    """What the programs depend on beside torch's own keys. Of the code only what they are made from."""
    import torch

    from chess_anti_engine.model import fast_forward

    code = hashlib.sha256(Path(str(fast_forward.__file__)).read_bytes())
    code.update(repr(SIZES).encode())
    return {"torch": str(torch.__version__), "cuda": str(torch.version.cuda), "python": platform.python_version(),
            "code": code.hexdigest()}


def folder_key(packed: bool) -> dict[str, str]:
    """``cache_key``, and for a net that takes packed rows the code that unpacks them. Without them the key is as it was before there were any."""
    if not packed:
        return cache_key()
    from chess_anti_engine.model import packed_forward

    return {**cache_key(), "packed": hashlib.sha256(Path(str(packed_forward.__file__)).read_bytes()).hexdigest()}


def cache_bytes(folder: Path) -> int:
    total = 0
    for root, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:   # a lock or temporary file that has just gone
                continue
    return total


def made_files(folder: Path) -> dict[str, list[Any]]:
    """Size and digest of every file in the ``KEPT`` parts. Torch's locks are left out: they hold nothing, and come and go. The line's 1,300 files (46 MB) take 0.1 s,
    and 0.4 s when they have to be read from the disk."""
    found: dict[str, list[Any]] = {}
    for part in KEPT:
        for root, _, names in os.walk(folder / part):
            for name in names:
                path = Path(root, name)
                try:
                    held = path.read_bytes()
                except FileNotFoundError:   # as in cache_bytes
                    continue
                if held:
                    found[str(path.relative_to(folder))] = [len(held), hashlib.sha256(held).hexdigest()]
    return found


def other_form(folder: Path, packed: bool) -> str | None:
    """What the folder is when it belongs to nets that are fed otherwise, else None. An empty one belongs to nobody."""
    if (folder / PACKED_MARK).exists():
        return None if packed else "the programs of nets that are fed packed rows (--packed-input)"
    if not packed or not folder.exists() or next(os.scandir(folder), None) is None:
        return None
    return "the programs of nets that are fed planes, or was begun for them (without --packed-input)"


def _demand_form(folder: Path, packed: bool) -> None:
    if (other := other_form(folder, packed)) is not None:
        raise NotCompiled(f"{folder} holds {other}. Nothing in it was touched: give this run a folder of its own")


def why_fill(folder: Path, packed: bool | None = None) -> str | None:
    """Why the folder has to be filled (anew), or None: its programs can be used. Files that were added since do no harm: a process with helpers may
    have made what it missed. ``packed``: the form in which the asker's net is fed; None: the one that the folder is for."""
    if not folder.exists():
        return "there was none"
    if packed is None:
        packed = (folder / PACKED_MARK).exists()
    if (other := other_form(folder, packed)) is not None:  # and then ``empty_cache`` refuses
        return f"it holds {other}"
    try:
        said = json.loads((folder / FILLED).read_text())
        was, made = said["key"], dict(said["files"])
    except FileNotFoundError:
        return "the last fill did not finish, or a player missed a program"
    except (ValueError, KeyError, TypeError) as exc:
        return f"{FILLED} does not read ({type(exc).__name__})"
    now = folder_key(packed)
    if was != now:
        had = was if isinstance(was, dict) else {}
        return "made with another " + ", ".join(k for k in {**now, **had} if had.get(k) != now.get(k))
    if (size := cache_bytes(folder)) > LIMIT_BYTES:
        return f"{size >> 20} MiB, over the limit of {LIMIT_BYTES >> 20}"
    try:
        there = made_files(folder)
    except OSError as exc:
        return f"a file in it does not read ({exc})"
    other = [k for k in made if there.get(k) != made[k]]
    return f"{len(other)} of its {len(made)} files are gone or not as they were made, the first is {other[0]}" if other else None


def empty_cache(folder: Path, packed: bool = False) -> None:
    """Refuses a folder of the other form. Programs for both forms would empty it for each other again and again, and other runs may share it."""
    folder = folder.resolve()  # a run that shares its programs with others holds a link to their folder
    if folder.name != CACHE:
        raise ValueError(f"not a folder of compiled programs: {folder}")
    _demand_form(folder, packed)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    if packed:
        from chess_anti_engine.simple_rl.common import write_json_atomic

        write_json_atomic(folder / PACKED_MARK, {"at": time.time()})


def mark_filled(folder: Path, why: str, seconds: float, packed: bool = False) -> None:
    """Every file and folder is on the disk before ``FILLED`` says so. Torch and triton sync nothing: after a crash of the machine an empty kernel could lie in a folder that counts as
    filled, and every try to play would end at it."""
    from chess_anti_engine.simple_rl.common import sync_file_system, write_json_atomic

    sync_file_system(folder)
    write_json_atomic(folder / FILLED, {"key": folder_key(packed), "why": why, "seconds": round(seconds, 1),
                                        "mib": cache_bytes(folder) >> 20, "at": time.time(), "files": made_files(folder)})


def use_cache(folder: Path, helpers: bool = True) -> None:
    """Point torch, triton and the CUDA driver at the folder. For a process that has not opened the card yet: the driver
    reads its variable once. ``helpers``: False keeps torch's compile helpers away from this process. It then loads its programs
    itself, and is to end when one is missing (``start``'s ``only_from``). Which programs run does not depend on it: torch leaves the
    number of helpers out of the keys by which it finds them. Triton's lists of files hold whole paths: a folder that several runs share has
    to be named by its own, and not by a run's link to it."""
    folder = folder.resolve()
    os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(folder / "inductor"), TRITON_CACHE_DIR=str(folder / "triton"),
                      CUDA_CACHE_PATH=str(folder / "cuda"), CUDA_CACHE_MAXSIZE=str(DRIVER_BYTES))
    if not helpers:
        os.environ[THREADS] = "1"


def helpers_started() -> bool:
    """Whether torch has started compile helpers beside this process: read off torch's own list of them."""
    from torch._inductor import async_compile

    return bool(async_compile._pool_set)


# ---------------------------------------------------------------- compiling

def sizes_for(max_rows: int) -> tuple[int, ...]:
    """The sizes that forwards of at most ``max_rows`` rows can need."""
    if not 1 <= max_rows <= SIZES[-1]:
        raise ValueError(f"forwards of {max_rows} rows: the compiled forward has programs for 1 to {SIZES[-1]}")
    return SIZES[:next(i for i, s in enumerate(SIZES) if s >= max_rows) + 1]


def compiled(model: Any, folder: Path, packed: bool = False) -> Any:
    """``model`` (a loaded net, search heads only) rewritten and compiled; the programs are made at the first forwards. ``packed``: it is fed packed
    rows and unpacks them itself (model/packed_forward.py). A folder of the other form is refused here too: a collect whose players loaded ahead has filled none."""
    _demand_form(folder, packed)
    import torch
    import torch._dynamo.config as config
    import torch._inductor.config as inductor

    from chess_anti_engine.model.fast_forward import FastForward
    from chess_anti_engine.model.packed_forward import PackedForward

    if os.environ.get("TORCHINDUCTOR_CACHE_DIR") != str(folder.resolve() / "inductor"):  # as use_cache names it
        raise NotCompiled(f"this process does not keep its programs in {folder} (use_cache)")
    if threading.current_thread() is not threading.main_thread():
        raise NotCompiled("compile in the main thread: before torch 2.12 a thread that imports cudagraph_trees damages the "
                          "heap when it ends")
    importlib.import_module("torch._inductor.cudagraph_trees")
    config.suppress_errors = False      # TORCHDYNAMO_SUPPRESS_ERRORS would run a net that does not compile as it is
    config.recompile_limit, config.fail_on_recompile_limit_hit = 64, True
    if os.environ.get(THREADS) == "1":  # torch reads the variable when it is imported, which may have been before use_cache
        inductor.compile_threads = 1
    return torch.compile((PackedForward if packed else FastForward)(model), dynamic=False, fullgraph=True)


def _same_bits(a: Any, b: Any) -> bool:
    """Whether two tensors hold the same numbers, bit by bit. To ``torch.equal`` alone the two zeros are one number, and by the bits alone what is no number would do."""
    import torch

    kind = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return a.dtype == b.dtype and torch.equal(a, b) and torch.equal(a.view(kind[a.element_size()]), b.view(kind[b.element_size()]))


def as_in_the_file(model: Any, checkpoint: Path) -> int:
    """Raises unless every tensor of ``model``, which has just been loaded from ``checkpoint``, is the file's, bit by bit. Returns how many were compared."""
    import torch

    held = model.state_dict()
    there = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
    with torch.no_grad():
        other = [k for k, t in held.items() if k not in there or not _same_bits(t.cpu(), there[k].to(t.dtype))]
    if other or not held:
        raise RuntimeError(f"the net that was loaded is not the one in {checkpoint}: {', '.join(other) or 'it holds nothing'}")
    return len(held)


def takes(evaluator: Any, model: Any) -> int:
    """Give ``evaluator``'s compiled net, whose programs have run, the weights of ``model`` (a loaded net, search heads only) in place of its own.

    The programs, and the graphs that hold them, read the weights where they lie. So the values are written there and nothing is compiled or
    captured again. They are those that ``compiled`` would make of ``model`` here: made by the same code, on the same device, and compared one by one
    after the copy, bit by bit. A net of another design is refused, because the programs hold the design. The evaluator then counts its replays from
    0, as one that was just built does. ``start`` must follow, as after ``compiled``. Returns how many tensors were compared."""
    import torch

    from chess_anti_engine.model.fast_forward import FastForward

    def parts(net: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """(what is not a tensor, the tensors, their kinds)."""
        tensors = {**dict(net.named_parameters()), **dict(net.named_buffers())}
        return ({k: x for k, x in vars(net).items() if not k.startswith("_")}, tensors,
                {k: (t.shape, t.dtype, t.device) for k, t in tensors.items()})

    held = getattr(evaluator.model, "_orig_mod", None)
    if not isinstance(held, FastForward):
        raise NotCompiled("this evaluator does not run the compiled forward")
    (design, old, kinds), (wanted, new, new_kinds) = parts(held), parts(type(held)(model))  # fed in the same form
    if design != wanted or kinds != new_kinds:
        raise NotCompiled("the programs were made for a net of another design")
    with torch.no_grad():
        for k, t in old.items():
            t.copy_(new[k])
        other = [k for k, t in old.items() if not _same_bits(t, new[k])]
    if other:
        raise NotCompiled(f"the running net did not take the new weights: {', '.join(other)}")
    weights_changed(evaluator.model)  # whoever keeps answers of this net has to forget them (mcts/leaf_cache.py)
    if (graphs := getattr(evaluator, "_eager_graphs", None)) is not None:
        graphs.replays = 0
        graphs.check_next()
    return len(old)


def counts_anew(evaluator: Any) -> None:
    """The evaluator of a process that plays another generation counts from where one stands that has been built for it: only its graphs are there already. Its
    counters run on for as long as it lives (``cuda_graph_stats``), and each generation's record is to hold its own."""
    evaluator._eager_relations_forwards = evaluator._chunked_forwards = evaluator._forward_chunks = evaluator._packed_rows_run = 0
    if (graphs := evaluator._eager_graphs) is not None:
        graphs.replays, graphs.captures, graphs.recaptures = 0, len(graphs._graphs), 0
        graphs.eager_over_max_rows = graphs.eager_over_max_graphs = 0


def realised_form(model: Any) -> str:
    """The form of the net that an evaluator holds, read off the net."""
    from chess_anti_engine.model.fast_forward import FastForward

    inner = getattr(model, "_orig_mod", None)
    if inner is None:
        return "lean16" if isinstance(model, FastForward) else MODULE
    return LEAN16_COMPILED if isinstance(inner, FastForward) else "module_compiled"


def programs() -> dict[str, int]:
    """torch's own counts in this process: programs made or loaded, breaks in a graph, programs found on disk."""
    from torch._dynamo.utils import counters

    return {"programs": int(counters["stats"]["unique_graphs"]), "breaks": int(sum(counters["graph_break"].values())),
            "from_disk": int(counters["inductor"]["fxgraph_cache_hit"])}


def _demand(sizes: Sequence[int], when: str) -> dict[str, int]:
    got = programs()
    if got["programs"] != len(sizes) or got["breaks"]:
        raise NotCompiled(f"{when}: {got['programs']} compiled programs and {got['breaks']} breaks for the {len(sizes)} batch "
                          f"sizes {tuple(sizes)}. The forward does not run as compiled")
    return got


# ---------------------------------------------------------------- the check before the first game

def legal_moves(boards: Sequence[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
    """(row, action id) of every legal move of the boards."""
    from chess_anti_engine.moves.encode import legal_move_indices

    each = [np.asarray(legal_move_indices(b), dtype=np.int64) for b in boards]
    return np.repeat(np.arange(len(each)), [len(e) for e in each]), np.concatenate(each)


def read_answers(policy: np.ndarray, wdl: np.ndarray, rows: np.ndarray, moves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(probability of each legal move, W - L of each row) from dense logits."""
    x = policy[rows, moves].astype(np.float64)
    top = np.full(len(policy), -np.inf)
    np.maximum.at(top, rows, x)
    e = np.exp(x - top[rows])
    prior = e / np.bincount(rows, e, len(policy))[rows]
    v = np.exp(wdl.astype(np.float64) - wdl.max(1, keepdims=True))
    v /= v.sum(1, keepdims=True)
    return prior, v[:, 0] - v[:, 2]


def exact_answers(model: Any, planes: np.ndarray, device: str, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Dense policy logits and wdl logits of the loaded net itself, in fp32."""
    import torch

    from chess_anti_engine.inference import _policy_output_full

    parts = []
    with torch.no_grad(), torch.autocast(torch.device(device).type, enabled=False):
        for i in range(0, len(planes), chunk):
            out = model(torch.from_numpy(planes[i:i + chunk]).to(device))
            parts.append((_policy_output_full(out).float().cpu().numpy(), out["wdl"].float().cpu().numpy()))
    return np.concatenate([p for p, _ in parts]), np.concatenate([w for _, w in parts])


def _kernels(folder: Path) -> set[tuple[str, int, int]]:
    """Every file below triton's folder, with what changes when it is written anew. triton writes none when it finds a kernel. When a kernel's description or the
    list of its files is missing, or the list names another folder, it makes the kernel anew inside the folder that is there, and puts files in the place of those with the same names."""
    found = set()
    for root, _, names in os.walk(folder / "triton"):
        for name in names:
            path = os.path.join(root, name)
            try:
                at = os.lstat(path)
            except FileNotFoundError:  # another process has just put it in its place
                continue
            found.add((path, at.st_ino, at.st_mtime_ns))
    return found


def _demand_from_disk(folder: Path, had: set[tuple[str, int, int]], rows: int) -> None:
    """The forward of ``rows`` rows that has just run found its program in ``folder``, and its kernels, whose files were ``had`` before."""
    got, new = programs(), _kernels(folder) - had
    if got["from_disk"] >= got["programs"] and not new:
        return
    (folder / FILLED).unlink(missing_ok=True)
    raise NotCompiled(f"the program for {rows} rows was not whole in {folder} ({got['from_disk']} of {got['programs']} programs found, {len(new)} files of kernels written), and a "
                      f"process without compile helpers makes none itself. {FILLED} is removed: the next collect makes them all anew before it plays")


#: The nets of this process whose programs have shown the planes that they make of packed rows, and for how many boards.
_LOOKED_AT: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()


def _fed(evaluator: Any, boards: Sequence[chess.Board], planes: np.ndarray) -> tuple[np.ndarray, Any]:
    """What the evaluator is given for these positions: ``planes``, or packed rows when its net takes them; then also what its programs have to show, if they have not."""
    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.encoding.packed_row import encode_rows, takes_packed_rows
    from chess_anti_engine.simple_rl.packed_check import Unpacking

    if not takes_packed_rows(evaluator):
        return planes, None
    return encode_rows([CBoard.from_board(b) for b in boards]), None if evaluator.model in _LOOKED_AT else Unpacking()


def start(evaluator: Any, sizes: Sequence[int], boards: Sequence[chess.Board], planes: np.ndarray,
          exact: tuple[np.ndarray, np.ndarray], only_from: Path | None = None) -> dict[str, Any]:
    """Run every size through the evaluator that the search will use, and hold its answers against the exact network's.
    Raises when a program is missing, a number is not finite or the answers are too far off. The net's own numbers are looked at, too: a bad one that these
    positions do not use (a promotion's) would change no answer here. Of a net that is fed packed rows every program also shows the planes that it makes of
    them, for boards that have what openings do not (packed_check.py), and one bit that is not the live encoder's ends the process. Once in a process: one
    that stays keeps its programs, and the weights of the next net go into them bit by bit (``takes``). ``only_from``: the folder of the programs, for a
    process that is to make none itself. It ends at the first one that is not there or does not run, and the folder counts as not filled from then on."""
    t0, had = time.monotonic(), set() if only_from is None else _kernels(only_from)
    net = evaluator.model
    if bad := [k.removeprefix("_orig_mod.") for k, t in (*net.named_parameters(), *net.named_buffers()) if not t.isfinite().all()]:
        raise NotCompiled(f"the net holds numbers that are not finite, in {', '.join(bad)}: its file is bad, or it does not fit fp16")
    rows, moves = legal_moves(boards)
    worst = {"prior_mean": 0.0, "value_mean": 0.0}
    fed, unpacking = _fed(evaluator, boards, planes)
    for n in sizes:
        try:
            wrong = [] if unpacking is None else unpacking.wrong(evaluator, n)  # before the first answer: ``DirectGPUEvaluator.unpacked`` says why
            pol, wdl = evaluator.evaluate_encoded(fed[np.arange(n) % len(boards)])
        except Exception:
            if only_from is not None:  # whatever it was, the next try is not to meet the same folder
                (only_from / FILLED).unlink(missing_ok=True)
            raise
        if only_from is not None:
            _demand_from_disk(only_from, had, n)
        if unpacking is not None and wrong:
            raise NotCompiled(f"the program for {n} rows does not make the live encoder's planes of packed rows: {len(wrong)} of the {len(unpacking.words)} boards of the check differ, "
                              f"the first is number {wrong[0]}")
        m = min(n, len(boards))
        r, a = rows[rows < m], moves[rows < m]
        if not (np.isfinite(pol[r, a]).all() and np.isfinite(wdl).all()):
            raise NotCompiled(f"the compiled forward gives numbers that are not finite at {n} rows: this net does not fit fp16")
        want, value = read_answers(exact[0][:m], exact[1][:m], r, a)
        got, v = read_answers(pol[:m], wdl[:m], r, a)
        far = {"prior_mean": float(np.bincount(r, np.abs(got - want), m).mean() / 2), "value_mean": float(np.abs(v - value).mean())}
        if not (far["prior_mean"] <= PRIOR_MEAN and far["value_mean"] <= VALUE_MEAN):
            raise NotCompiled(f"the compiled forward's answers at {n} rows are {far['prior_mean']:.4f} (prior) and "
                              f"{far['value_mean']:.4f} (value) from the exact network's; allowed are {PRIOR_MEAN} and {VALUE_MEAN}")
        worst = {k: max(worst[k], far[k]) for k in worst}
    if unpacking is not None:
        _LOOKED_AT[net] = len(unpacking.words)
    return {"sizes": list(sizes), **_demand(sizes, "at the start"), **{k: round(x, 6) for k, x in worst.items()},
            "positions": len(boards), **({"unpacked_positions": _LOOKED_AT[net]} if net in _LOOKED_AT else {}), "start_s": round(time.monotonic() - t0, 3)}


def finish(evaluator: Any, sizes: Sequence[int]) -> None:
    """After the last game: still the same programs, and every forward ran as one of them."""
    _demand(sizes, "after play")
    stats = evaluator.cuda_graph_stats
    if stats is not None and (stats["graphs"] != len(sizes) or stats["eager_over_max_rows"] or stats["eager_over_max_graphs"]
                              or stats["eager_relations"]):
        raise NotCompiled(f"forwards ran outside the {len(sizes)} captured programs: {stats}")
