"""Install self-check for the UCI engine: ``deepfin --selfcheck``.

One line per component (``PASS`` / ``FAIL`` / ``SKIP`` plus a short reason),
then ``SELFCHECK PASS`` or ``SELFCHECK FAIL``; the exit status is 0 only when
nothing failed. ``--json`` prints the same results as one JSON object.

Every component is a behavioural assertion where one is possible, not an
import probe: the C encoder is compared against the pure-Python reference
encoder, a short C Gumbel search must leave its visits in the C tree, and the
engine itself is driven through a UCI exchange in a subprocess.

This module also owns the engine's startup gate (:func:`enforce_startup_gate`),
called from ``uci/__main__.py`` before the first protocol line. It refuses to
start on a missing, ABI-incompatible or stale required extension, or a feature
encoder that yields all-zero planes, instead of letting the engine play on a
silently degraded install. Its import + symbol + ABI part is the shared
``chess_anti_engine.ext_check.extension_problems``, which the worker,
``run.py`` (train/tune) and the ``train.sh`` gate run as well; the content
freshness and feature-plane checks below are specific to this gate.

Only the standard library (and the stdlib-only ``ext_check``) is imported at
module level, so the self-check can
report a broken torch or a missing extension as a FAIL line rather than dying
on import.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, cast

from chess_anti_engine import ext_check as _ext_check
from chess_anti_engine.uci import gc_policy

if TYPE_CHECKING:
    import numpy as np

    from chess_anti_engine.position import Position

Status = Literal["PASS", "FAIL", "SKIP"]

# Tested interpreters: 3.10 (production host venv) and 3.13 (CI, `uv.lock`).
# `requires-python` carries the floor; nothing above 3.13 has been run.
MIN_PYTHON: tuple[int, int, int] = (3, 10, 12)
MAX_PYTHON_EXCLUSIVE: tuple[int, int] = (3, 14)

# The extension/symbol/ABI tables and the rebuild instructions are shared with
# selfplay, the worker and training: one definition in `chess_anti_engine.ext_check`.
REQUIRED_EXTENSIONS: tuple[str, ...] = _ext_check.REQUIRED_EXTENSIONS
# The C Syzygy prober is in the shared list (selfplay's tablebase labels read
# it); the engine's root shortcut and leaf probe call further symbols of it.
TB_EXT = _ext_check.TB_EXT
UCI_EXTRA_SYMBOLS: dict[str, tuple[str, ...]] = {
    # The leaf encoders fill missing history (`HistoryFill`); a build without it
    # would fill the root's planes and not the leaves'.
    # Older builds accept the tree rule but ignore it in PUCT (#1581).
    _ext_check.MCTS_TREE_EXT: ("CBOARD_HISTORY_FILL", "PUCT_REPETITION_RULE"),
    TB_EXT: ("init", "free", "path", "table_counts", "probe_root_fen", "probe_wdl_fen",
             "generation", "probe_wdl_batch", "probe_dtz", "last_root_probe_stats",
             "FATHOM_COMMIT"),
}
# CBoard methods only the engine calls: the leaf probe's positive-clock DTZ
# rule (`uci/tb_leaf.py`) and the search root's missing history (`HistoryFill`).
# Kept out of the shared REQUIRED_CBOARD_METHODS: selfplay and training never
# call them.
UCI_EXTRA_CBOARD_METHODS: tuple[str, ...] = ("repetition_free_since_zeroing", "set_history_fill")
UCI_EXTENSIONS: tuple[str, ...] = REQUIRED_EXTENSIONS + tuple(
    name for name in UCI_EXTRA_SYMBOLS if name not in REQUIRED_EXTENSIONS)
REQUIRED_SYMBOLS: dict[str, tuple[str, ...]] = _ext_check.REQUIRED_SYMBOLS
REQUIRED_CBOARD_METHODS: tuple[str, ...] = _ext_check.REQUIRED_CBOARD_METHODS
REQUIRED_MCTSTREE_METHODS: tuple[str, ...] = _ext_check.REQUIRED_MCTSTREE_METHODS
FORCE_REBUILD_COMMAND = _ext_check.FORCE_REBUILD_COMMAND
SETUP_FORCE_COMMAND = _ext_check.SETUP_FORCE_COMMAND
REBUILD_HINT = _ext_check.REBUILD_HINT

# Development escape hatch for the startup gate (never for an operator).
ALLOW_UNVERIFIED_ENV = "DEEPFIN_ALLOW_UNVERIFIED_EXTENSIONS"

# Positions for the encoder parity and move-generation checks: the start
# position, Kiwipete (castling, pins, promotions nearby), an en-passant
# square, a black-to-move pawn ending, black to move with ASYMMETRIC castling
# rights (each of the four castling planes distinct), perft position 5
# (promotions, capture- and underpromotions), and a halfmove clock of 99 --
# plus the start position after each of ENCODER_HISTORIES and
# REPETITION_HISTORIES (the repetition planes). The self-check runs without python-chess (#1831): it
# compares the C code with outputs recorded once from the Python reference
# implementations (GOLDEN_FILE, written by scripts/make_selfcheck_golden.py and
# pinned against them by tests/test_uci_selfcheck_golden.py).
ENCODER_FENS: tuple[str, ...] = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/2k5/3p4/p2P1p2/P2P1P2/8/3K4/8 b - - 4 40",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/8/4k3/8/2P5/4K3/8/8 w - - 99 120",
)
ENCODER_HISTORIES: tuple[tuple[str, ...], ...] = (
    ("e2e4", "e7e5", "g1f3", "b8c6"),
    # Back to the start position: the CURRENT position is a repetition.
    ("g1f3", "g8f6", "f3g1", "f6g8"),
)
# The lc0 history encodings compared. PRODUCTION_ENCODING is what every
# production net reads (checkpoint arch ``input_history_encoding``), with
# ``history_rep_fix: true`` -- so it is compared under the fix
# (``rep_fix.scoped(True)``), the regime in which the C encoder marks every
# history slot's repetition exactly as the Python reference does. "legacy"
# stays because the engine still reads it: it is the ModelConfig default, so
# the loader gives it to a checkpoint whose arch names no history encoding,
# and this self-check's own tiny-net search (`check_search`) runs on it.
PRODUCTION_ENCODING = "lc0_root_legacy_meta"
ENCODINGS: tuple[str, ...] = ("legacy", PRODUCTION_ENCODING)
# Histories compared under PRODUCTION_ENCODING only: an EARLIER history slot
# repeats. The legacy C encoder marks only the current position's repetition,
# while its Python reference marks every slot, so legacy has no reference for
# these. The first sets the slot-1 plane (25); the second sets slots 3-7
# (38, 51, 64, 77, 90), of which the C encoder WITHOUT the fix marks only 38
# and 51 (it rebuilds slots from a hash stack that irreversible moves clear).
REPETITION_HISTORIES: tuple[tuple[str, ...], ...] = (
    ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3"),
    ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8", "e2e4", "e7e5"),
)
ENCODER_ATOL = 1e-6
FEATURE_VERSIONS: tuple[str, ...] = ("v1", "v2_threats")
GOLDEN_FILE = Path(__file__).with_name("selfcheck_golden.npz")

# (fen, depth, nodes): published perft values.
PERFT_CASES: tuple[tuple[str, int, int], ...] = (
    (ENCODER_FENS[0], 3, 8902),
    (ENCODER_FENS[1], 2, 2039),
    (ENCODER_FENS[5], 2, 1486),  # perft position 5: promotions in the tree
)

# (fen, expected raw Syzygy WDL from the side to move). 3-man tables only, so
# any standard 3-5-man (or larger) set answers them.
SYZYGY_CASES: tuple[tuple[str, int], ...] = (
    ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", 2),   # KQvK, white to move: win
    ("4k3/8/8/8/8/8/8/3QK3 b - - 0 1", -2),  # same, black to move: loss
    ("4k3/8/8/8/8/8/8/3BK3 w - - 0 1", 0),   # KBvK: draw
)

# (men, table, fen, expected WDL), probed only when the table is in the path.
SYZYGY_LARGER_CASES: tuple[tuple[int, str, str, int], ...] = (
    (5, "KQQRvK", "8/8/8/7k/8/8/8/QQRK4 w - - 0 1", 2),
    (6, "KQQRRvK", "8/8/8/7k/8/8/8/QQRRK3 w - - 0 1", 2),
)

SEARCH_SIMS = 32
UCI_GO_NODES = 64
UCI_TIMEOUT_FAST_S = 120.0
# A cold torch.compile (max-autotune by default) runs inside the readyok wait.
UCI_TIMEOUT_COMPILED_S = 900.0
# Engine output that means the session is not healthy, whatever move followed.
# Grepped from uci/__main__.py and uci/engine.py: strict startup (#1263), the
# extension gate, and every unsearched-move / degraded-path report (#1261/#1263).
UCI_FAILURE_MARKERS: tuple[str, ...] = (
    "engine startup failed:",
    "refusing to start",
    "search error:",
    "search not started",
    "search did not stop in time",
    "search incomplete reason=",
    "bestmove_fallback_used=",
    "engine unhealthy",
    "DEGRADED",
    "REFUSED by the C tablebase prober",
)
# On the compiled path the engine pads every forward to a fixed bucket ladder,
# warms every bucket before ``readyok`` and then verifies that each evaluator
# ran all of them (one ``warmup verified`` line per evaluator). The non-fast
# self-check REQUIRES those lines, and fails on any shape first met after the
# warm-up: this is the check that the padded / compiled path is complete.
WARMUP_VERIFIED_MARKER = "info string warmup verified:"
# The engine process's garbage-collector policy (`uci/gc_policy.py`) prints
# this once it is installed, read back from the collector. Required: a policy
# that silently was not installed would leave full collections of the whole
# start-up heap (82-264 ms) free to run on a move's clock.
GC_POLICY_MARKER = "info string gc policy:"
FIRST_SEEN_SHAPE_MARKER = "first-seen batch shape after warmup"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str


class CheckFailed(Exception):
    """A component's assertion failed; the message is the FAIL reason."""


class CheckSkipped(Exception):
    """A component does not apply to this invocation; the message says why."""


@dataclass(frozen=True)
class SelfcheckOptions:
    checkpoint: str | None = None
    syzygy_path: str | None = None
    devices: tuple[str, ...] = ()
    run_uci: bool = True
    # Engine flags given alongside --selfcheck, passed to the engine unchanged.
    engine_args: tuple[str, ...] = ()
    # --no-compile for the UCI exchange (fast, but not the default play path).
    fast: bool = False
    uci_timeout_s: float | None = None
    # Syzygy checksum verification (``check_syzygy_checksums``): explicit lists
    # (--syzygy-checksums, repeatable; "builtin" names the shipped manifest),
    # off with --no-syzygy-checksums, NOT VERIFIED -> FAIL with
    # --syzygy-require-checksums.
    syzygy_checksums: tuple[str, ...] = ()
    verify_syzygy_checksums: bool = True
    require_syzygy_checksums: bool = False
    syzygy_checksum_threads: int = 4


# ── helpers ────────────────────────────────────────────────────────────────


def _one_line(text: str, limit: int = 400) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _run_check(name: str, fn: Callable[[], str], *, limit: int = 400) -> CheckResult:
    try:
        return CheckResult(name, "PASS", _one_line(fn(), limit))
    except CheckSkipped as exc:
        return CheckResult(name, "SKIP", _one_line(str(exc), limit))
    except CheckFailed as exc:
        return CheckResult(name, "FAIL", _one_line(str(exc), limit))
    except Exception as exc:  # any other error inside a check is a failure of that check
        return CheckResult(name, "FAIL", _one_line(f"{type(exc).__name__}: {exc}", limit))


def source_root() -> Path | None:
    """The source checkout this package runs from, or None for a wheel install.

    An editable / in-place install imports the package from the checkout, so
    the checkout's ``setup.py`` and the freshness tool sit beside it. A regular
    ``pip install .`` copies only the package (and the built ``.so``) into
    site-packages, where there are no sources to compare against.
    """
    root = Path(__file__).resolve().parents[2]
    if (root / "setup.py").is_file() and (root / "scripts" / "check_c_extensions_fresh.py").is_file():
        return root
    return None


def _load_freshness_tool(root: Path) -> ModuleType:
    """Load ``scripts/check_c_extensions_fresh.py`` — the gate train.sh uses."""
    path = root / "scripts" / "check_c_extensions_fresh.py"
    spec = importlib.util.spec_from_file_location("_deepfin_check_c_extensions_fresh", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MTIME_FALLBACK_NOTE = (
    "mtime check: this extension has no build record, so a checkout or a copy that "
    "rewrites timestamps can also trigger this; recompiling with "
    f"`{FORCE_REBUILD_COMMAND}` (production host: "
    "`python scripts/build_production_extensions.py`) clears it and writes a record"
)


def _freshness_rows(
    root: Path, modules: Sequence[str] = UCI_EXTENSIONS,
) -> list[tuple[str, str, str | None]]:
    """(module, method, problem-or-None) per extension.

    Content check against the build record setup.py wrote beside the built
    file (``chess_anti_engine/ext_build_record.py``); for an extension built
    before records existed, the repo's mtime gate is the fallback.
    """
    from chess_anti_engine.ext_build_record import check_record

    tool = _load_freshness_tool(root)
    deps = {spec.module: tuple(spec.dependencies) for spec in tool.EXTENSION_SPECS}
    unknown = sorted(set(modules) - set(deps))
    if unknown:
        raise RuntimeError(f"freshness tool has no dependency list for {unknown}")
    rows: list[tuple[str, str, str | None]] = []
    mtime_issues: list[str] | None = None
    for name in modules:
        # The in-place build under `root` (what a source-checkout import loads).
        ext_file = tool._first_existing(tool._extension_outputs(root, name))
        if ext_file is None:
            rows.append((name, "none", f"{name} is not built under {root}"))
            continue
        res = check_record(ext_file, root=root, inputs=deps[name])
        if res.verdict == "ok":
            rows.append((name, "content", None))
        elif res.verdict != "no_record":
            rows.append((name, "content", f"{name}: {res.detail}"))
        else:
            if mtime_issues is None:
                mtime_issues = list(tool.check_extensions(root))
            issues = [i for i in mtime_issues if i.split(" ", 1)[0] == name]
            rows.append((name, "mtime", "; ".join(issues) if issues else None))
    return rows


def freshness_problems(root: Path, modules: Sequence[str] = UCI_EXTENSIONS) -> list[str]:
    """Stale-build problems for ``modules`` (content check, mtime fallback)."""
    rows = _freshness_rows(root, modules)
    problems = [problem for _, _, problem in rows if problem]
    if any(problem and method == "mtime" for _, method, problem in rows):
        problems.append(MTIME_FALLBACK_NOTE)
    return problems


def required_abi() -> int:
    return _ext_check.required_abi()


def extension_problems(
    *, abi_required: Callable[[], int] | None = None,
) -> list[str]:
    """Import + symbol + ABI problems for every extension the engine needs:
    the shared set (see ``ext_check``) plus the UCI-only C Syzygy prober."""
    # Resolve `required_abi` here, at call time, so patching this module's
    # name (as the tests do) still reaches the shared check.
    abi_fn = required_abi if abi_required is None else abi_required
    return _ext_check.extension_problems(abi_required=abi_fn) + uci_extension_problems()


def uci_extension_problems() -> list[str]:
    """Problems with the extensions only the engine needs (``UCI_EXTRA_SYMBOLS``)."""
    problems: list[str] = []
    for name, symbols in UCI_EXTRA_SYMBOLS.items():
        if name in REQUIRED_EXTENSIONS:
            try:
                importlib.import_module(name)
            except ImportError:
                continue  # the shared check already reports the module
        missing = _ext_check.missing_symbols(name, symbols)
        if missing:
            problems.append(
                f"{name} lacks {', '.join(missing)} (not built, or built from older source)"
            )
    try:
        cboard = importlib.import_module(_ext_check.LC0_EXT).CBoard
    except (ImportError, AttributeError):
        return problems  # the shared check already reports the module / CBoard
    missing_methods = [
        f"CBoard.{meth}" for meth in UCI_EXTRA_CBOARD_METHODS if not hasattr(cboard, meth)
    ]
    if missing_methods:
        problems.append(
            f"{_ext_check.LC0_EXT} lacks {', '.join(missing_methods)} (built from older source)"
        )
    return problems


def _encoder_positions() -> list[Position]:
    """The self-check positions, built by the engine's own `Position` (no
    python-chess): ENCODER_FENS, then the start position after each of
    ENCODER_HISTORIES and REPETITION_HISTORIES (history and repetition planes
    are part of the check). Build them inside the ``rep_fix`` regime they are
    encoded under: per-slot repetition flags are recorded at push time."""
    from chess_anti_engine.position import from_fen, startpos

    positions = [from_fen(fen) for fen in ENCODER_FENS]
    for moves in (*ENCODER_HISTORIES, *REPETITION_HISTORIES):
        with_history = startpos()
        for uci in moves:
            with_history.push(uci)
        positions.append(with_history)
    return positions


def _golden() -> dict[str, Any]:
    """The recorded reference outputs (GOLDEN_FILE): ``fens``, ``legal_<i>``
    (sorted UCI strings) and ``planes_<i>_<encoding>_<version>`` per position
    and each of its `encodings_for` encodings."""
    import numpy as np

    if not GOLDEN_FILE.is_file():
        raise CheckFailed(f"the recorded reference outputs are missing: {GOLDEN_FILE}")
    with np.load(GOLDEN_FILE, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def encodings_for(index: int) -> tuple[str, ...]:
    """The history encodings self-check position `index` is compared under:
    REPETITION_HISTORIES positions have no legacy reference."""
    return ENCODINGS if index < len(ENCODER_FENS) + len(ENCODER_HISTORIES) else (
        PRODUCTION_ENCODING,)


def _golden_planes(index: int, encoding: str, version: str) -> np.ndarray:
    return _golden()[f"planes_{index}_{encoding}_{version}"]


def feature_planes_nonzero_problem() -> str | None:
    """The engine's encoder on the start position must fill feature planes.

    The cheap form of the encoder check, run by the startup gate: a missing or
    broken feature encoder used to yield 112 LC0 planes plus all-zero feature
    planes, which the net then reads as a real (and wrong) position.

    The start position comes from `Position` (#1831 slice 9): the gate runs at
    every engine start, which therefore imports no python-chess. It is the
    board ``CBoard.from_board(chess.Board())`` built
    (tests/test_uci_no_pychess.py checks the planes are identical).
    """
    from chess_anti_engine.encoding.cboard_encode import encode_cboard
    from chess_anti_engine.position import startpos

    planes = encode_cboard(startpos().cboard(), input_extra_features="v2_threats")
    if not planes[112:].any():
        return "feature planes 112+ are all zero on the start position (feature encoder not taken)"
    return None


def startup_problems(root: Path | None = None, *, check_freshness: bool = True) -> list[str]:
    """Everything the engine refuses to start on. Cheap (milliseconds)."""
    problems = extension_problems()
    if problems:
        return problems  # later checks would only re-raise the same import error
    if check_freshness:
        root = source_root() if root is None else root
        if root is not None:
            problems += [
                issue if issue == MTIME_FALLBACK_NOTE else f"{issue} (stale build)"
                for issue in freshness_problems(root)
            ]
    try:
        zero = feature_planes_nonzero_problem()
    except Exception as exc:
        zero = f"encoder raised {type(exc).__name__}: {exc}"
    if zero is not None:
        problems.append(zero)
    return problems


def enforce_startup_gate(
    *,
    stream=None,
    problems_fn: Callable[[], list[str]] = startup_problems,
) -> int | None:
    """Engine-startup refusal. Returns an exit code to stop with, or None to go on.

    ``DEEPFIN_ALLOW_UNVERIFIED_EXTENSIONS=1`` downgrades the refusal to a
    warning for development (e.g. iterating on a .c file between rebuilds).
    """
    out = sys.stderr if stream is None else stream
    problems = problems_fn()
    if not problems:
        return None
    allow = os.environ.get(ALLOW_UNVERIFIED_ENV, "").strip().lower() in {"1", "true", "yes"}
    head = "deepfin: WARNING, starting anyway" if allow else "deepfin: refusing to start"
    print(f"{head}: the C extensions do not match this install:", file=out)
    for problem in problems:
        print(f"  - {problem}", file=out)
    if allow:
        print(f"  ({ALLOW_UNVERIFIED_ENV} is set; results from this engine are not trustworthy)",
              file=out)
        return None
    print(f"Fix: {REBUILD_HINT}. Diagnose with `deepfin --selfcheck`. "
          f"Development override: {ALLOW_UNVERIFIED_ENV}=1.", file=out)
    out.flush()
    return 2


# ── components ─────────────────────────────────────────────────────────────


def check_python(
    version: tuple[int, int, int] | None = None, *, gil_enabled: bool | None = None,
) -> str:
    v = tuple(sys.version_info[:3]) if version is None else version
    shown = ".".join(str(x) for x in v)
    supported = f">={'.'.join(map(str, MIN_PYTHON))},<{'.'.join(map(str, MAX_PYTHON_EXCLUSIVE))}"
    if v < MIN_PYTHON or v[:2] >= MAX_PYTHON_EXCLUSIVE:
        raise CheckFailed(f"Python {shown} is outside the supported range {supported}")
    if gil_enabled is None:
        probe = getattr(sys, "_is_gil_enabled", None)
        gil_enabled = True if probe is None else bool(probe())
    if not gil_enabled:
        raise CheckFailed(
            f"Python {shown} is running free-threaded (GIL disabled); the C extensions "
            "require a standard GIL-enabled interpreter"
        )
    return f"Python {shown} ({sys.implementation.name}) in {supported}"


def _arch_supports(arch_list: Sequence[str], capability: tuple[int, int]) -> bool:
    """Whether a torch build compiled for ``arch_list`` can run on ``capability``.

    ``sm_XY`` cubins run on the same major with minor >= Y; ``compute_XY`` PTX
    JIT-compiles forward to any newer device. Arch-specific suffixes
    (``sm_90a``) are treated like their base.
    """
    major, minor = capability
    for arch in arch_list:
        kind, _, digits = arch.partition("_")
        digits = "".join(ch for ch in digits if ch.isdigit())
        if len(digits) < 2:
            continue
        a_major, a_minor = int(digits[:-1]), int(digits[-1])
        if kind == "sm" and a_major == major and a_minor <= minor:
            return True
        if kind == "compute" and (a_major, a_minor) <= (major, minor):
            return True
    return False


def resolve_devices(requested: Sequence[str], torch_mod: ModuleType | None = None) -> list[str]:
    """``--devices``/``--device`` as the engine would resolve them."""
    devices = [d for d in requested if d and d != "auto"]
    if devices:
        return devices
    torch = importlib.import_module("torch") if torch_mod is None else torch_mod
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def check_torch(requested: Sequence[str], torch_mod: ModuleType | None = None) -> str:
    try:
        torch = importlib.import_module("torch") if torch_mod is None else torch_mod
    except ImportError as exc:
        raise CheckFailed(f"torch is not importable ({exc}); see docs/install.md") from exc
    cuda_build = getattr(torch.version, "cuda", None)
    available = bool(torch.cuda.is_available())
    count = int(torch.cuda.device_count()) if available else 0
    parts = [f"torch {torch.__version__}", f"CUDA build {cuda_build or 'none (CPU wheel)'}"]
    gpus = [f"cuda:{i}={torch.cuda.get_device_name(i)}" for i in range(count)]
    parts.append(f"GPUs: {', '.join(gpus) if gpus else 'none visible'}")
    devices = resolve_devices(requested, torch)
    arch_list = list(torch.cuda.get_arch_list()) if available else []
    for dev in devices:
        if dev == "cpu":
            continue
        if not dev.startswith("cuda"):
            raise CheckFailed(f"unsupported device {dev!r} (use cpu or cuda[:N])")
        if not available:
            raise CheckFailed(
                f"device {dev} requested but torch.cuda.is_available() is False "
                f"(CUDA build {cuda_build or 'none: this is the CPU wheel'}); install a CUDA "
                "build of torch that supports this GPU and driver (docs/install.md)"
            )
        index = int(dev.split(":", 1)[1]) if ":" in dev else 0
        if index >= count:
            raise CheckFailed(f"device {dev} requested but only {count} CUDA device(s) are visible")
        cap = tuple(torch.cuda.get_device_capability(index))
        cap_str = f"sm_{cap[0]}{cap[1]}"
        if not _arch_supports(arch_list, (int(cap[0]), int(cap[1]))):
            raise CheckFailed(
                f"{dev} ({torch.cuda.get_device_name(index)}) is {cap_str}, but this torch "
                f"(CUDA {cuda_build}) was built for {' '.join(arch_list) or 'no architectures'}; "
                f"install a torch build whose CUDA version supports {cap_str} "
                "(a newer cuXXX wheel, see docs/install.md)"
            )
        try:
            value = float((torch.ones(8, device=dev) * 2).sum().item())
        except Exception as exc:
            raise CheckFailed(f"tensor op on {dev} failed: {type(exc).__name__}: {exc}") from exc
        if value != 16.0:
            raise CheckFailed(f"tensor op on {dev} returned {value}, expected 16.0")
    parts.append(f"tensor op OK on {', '.join(devices)}")
    return "; ".join(parts)


def check_extensions(*, abi_required: Callable[[], int] | None = None) -> str:
    abi_fn = required_abi if abi_required is None else abi_required
    problems = extension_problems(abi_required=abi_fn)
    if problems:
        raise CheckFailed("; ".join(problems) + f"; fix: {REBUILD_HINT}")
    mcts = importlib.import_module("chess_anti_engine.mcts._mcts_tree")
    return (
        f"{len(UCI_EXTENSIONS)} required extensions import with the expected symbols; "
        f"_mcts_tree ABI_VERSION={mcts.ABI_VERSION} (required {abi_fn()})"
    )


def check_freshness(root: Path | None = None, *, use_source_root: bool = True) -> str:
    if root is None and use_source_root:
        root = source_root()
    if root is None:
        raise CheckSkipped(
            "not a source checkout (regular wheel install): no sources to compare; the "
            "ABI/symbol and behavioural checks still apply"
        )
    rows = _freshness_rows(root)
    problems = freshness_problems(root)
    if problems:
        raise CheckFailed("; ".join(problems))
    by_content = [name.rsplit(".", 1)[-1] for name, method, _ in rows if method == "content"]
    by_mtime = [name.rsplit(".", 1)[-1] for name, method, _ in rows if method == "mtime"]
    detail = []
    if by_content:
        detail.append(f"source content matches the build record for {', '.join(by_content)}")
    if by_mtime:
        detail.append(f"no build record, newer than sources by mtime: {', '.join(by_mtime)}")
    return "; ".join(detail)


def check_encoder(
    *,
    c_encode: Callable[..., np.ndarray] | None = None,
    reference: Callable[[int, str, str], np.ndarray] = _golden_planes,
) -> str:
    """Both C encoders (``encode_cboard`` and the search tree's leaf encoder)
    against the Python reference planes recorded in GOLDEN_FILE, for every
    self-check position, history encoding (`encodings_for`) and feature
    version -- under ``history_rep_fix`` on, the production regime, scoped to
    this check (its boards are built and discarded inside it)."""
    from chess_anti_engine.encoding import rep_fix

    with rep_fix.scoped(True):
        return _check_encoder_planes(c_encode, reference)


def _check_encoder_planes(
    c_encode: Callable[..., np.ndarray] | None,
    reference: Callable[[int, str, str], np.ndarray],
) -> str:
    import numpy as np

    from chess_anti_engine.encoding.cboard_encode import encode_cboard
    from chess_anti_engine.mcts import _mcts_tree

    encode = encode_cboard if c_encode is None else c_encode
    positions = _encoder_positions()
    fens = [str(f) for f in _golden()["fens"]]
    if fens != [p.fen() for p in positions]:
        raise CheckFailed(f"the recorded reference outputs are for other positions: {fens}")
    n_compared = 0
    for i, position in enumerate(positions):
        for encoding in encodings_for(i):
            for version in FEATURE_VERSIONS:
                got = np.asarray(encode(
                    position.cboard(), input_history_encoding=encoding,
                    input_extra_features=version,
                ))
                if not got[112:].any():
                    raise CheckFailed(
                        f"{version} feature planes are all zero for {position.fen()} "
                        "(C feature encoder not taken)"
                    )
                want = np.asarray(reference(i, encoding, version))
                if got.shape != want.shape or not np.allclose(
                        got, want, rtol=0.0, atol=ENCODER_ATOL):
                    diff = (float(np.abs(got - want).max()) if got.shape == want.shape
                            else f"shape {got.shape} vs {want.shape}")
                    raise CheckFailed(
                        f"C encoder differs from the recorded Python reference ({version}, "
                        f"{encoding}, {position.fen()}): max |diff| {diff}"
                    )
                n_compared += 1
    # The search tree encodes leaves with its own compiled copies of the
    # encoder, one per history encoding.
    leaf_encoders = {
        "legacy": _mcts_tree.batch_encode_146,
        PRODUCTION_ENCODING: _mcts_tree.batch_encode_146_lc0_root_legacy_meta,
    }
    for encoding, leaf_encode in leaf_encoders.items():
        indices = [i for i in range(len(positions)) if encoding in encodings_for(i)]
        out = np.zeros((len(indices), 175, 8, 8), dtype=np.float32)
        leaf_encode([positions[i].cboard() for i in indices], out)
        for row, i in enumerate(indices):
            want = np.asarray(reference(i, encoding, "v2_threats"))
            if not np.allclose(out[row], want, rtol=0.0, atol=ENCODER_ATOL):
                raise CheckFailed(
                    f"C tree leaf encoder differs from the recorded Python reference "
                    f"({encoding}) for {positions[i].fen()}"
                )
    return (
        f"C encoders (CBoard + tree leaf encoder) match the recorded Python reference on "
        f"{len(positions)} positions ({n_compared} position x encoding x version cases: "
        f"{'/'.join(ENCODINGS)}, {'/'.join(FEATURE_VERSIONS)}, history_rep_fix on); "
        "feature planes non-zero"
    )


def check_movegen() -> str:
    """The C move generator's legal moves (as `Position` reads them, and the
    raw count of ``CBoard.legal_move_indices``) against the legal moves
    recorded from python-chess in GOLDEN_FILE; then the published perft
    values."""
    from chess_anti_engine.position import from_fen

    golden = _golden()
    positions = _encoder_positions()
    for i, position in enumerate(positions):
        want = sorted(str(m) for m in golden[f"legal_{i}"])
        got = sorted(position.legal_moves())
        if got != want:
            raise CheckFailed(
                f"the C move generator's legal moves differ from the recorded reference for "
                f"{position.fen()}: missing {sorted(set(want) - set(got))[:6]}, "
                f"extra {sorted(set(got) - set(want))[:6]}"
            )
        c_count = len(position.cboard().legal_move_indices())
        if c_count != len(want):
            raise CheckFailed(
                f"CBoard has {c_count} legal moves, the recorded reference {len(want)}, "
                f"for {position.fen()}"
            )
    try:
        perft_mod = importlib.import_module("chess_anti_engine.encoding._perft_ext")
    except ImportError:
        return (f"C legal moves match the recorded reference on {len(positions)} "
                "positions (perft extension not built; perft skipped)")
    for fen, depth, nodes in PERFT_CASES:
        got = int(perft_mod.perft(from_fen(fen).cboard(), depth))
        if got != nodes:
            raise CheckFailed(f"perft({depth}) = {got}, expected {nodes}, for {fen}")
    return (f"C legal moves match the recorded reference on {len(positions)} positions; perft "
            f"{', '.join(f'd{d}={n}' for _, d, n in PERFT_CASES)} correct")


def _tiny_model():
    import torch

    from chess_anti_engine.model import ModelConfig, build_model

    torch.manual_seed(0)
    return build_model(ModelConfig(kind="tiny")).eval()


def check_search(device: str = "cpu") -> str:
    import numpy as np

    from chess_anti_engine.inference import LocalModelEvaluator
    from chess_anti_engine.mcts._mcts_tree import MCTSTree
    from chess_anti_engine.mcts.gumbel import GumbelConfig
    from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
    from chess_anti_engine.position import IllegalMoveError, startpos

    root = startpos()
    evaluator = LocalModelEvaluator(_tiny_model(), device=device)
    result = run_gumbel_root_many_c(
        None, None, cboards=[root.cboard()], device=device, rng=np.random.default_rng(0),
        cfg=GumbelConfig(topk=8, add_noise=False, temperature=0.0),
        evaluator=evaluator, per_game_simulations=[SEARCH_SIMS],
    )
    # Typed as object: the runtime check is the point (a Python fallback would
    # hand back its own tree type).
    tree = cast("object", result[4])
    roots = result[5]
    if not isinstance(tree, MCTSTree):
        raise CheckFailed(f"search returned a {type(tree).__name__}, not the C MCTSTree")
    _, visits = tree.get_children_visits(roots[0])
    total = int(np.asarray(visits).sum())
    if total != SEARCH_SIMS:
        raise CheckFailed(f"C tree root holds {total} visits after a {SEARCH_SIMS}-sim search")
    try:
        move = root.uci(int(result[1][0]))
    except IllegalMoveError as exc:
        raise CheckFailed(f"C search chose action {result[1][0]}, which is not legal") from exc
    return (f"{SEARCH_SIMS}-sim C Gumbel search on a random tiny net ({device}): "
            f"{total} visits in the C tree, {tree.node_count()} nodes, chose legal {move}")


def check_checkpoint(
    path: str | None, device: str = "cpu", *, evaluator_factory: Callable[..., Any] | None = None,
) -> str:
    """Load exactly as the engine does, then demand a complete load and a finite forward.

    ``load_model_from_checkpoint`` is the engine's loader; its tolerant
    migrations (torch.compile prefix, fused qkv, v1 -> v2_threats input columns)
    are reported as notes, not failures. FAIL means the loader refused, or a
    model tensor was left at its random initialisation, or the forward pass is
    not finite.
    """
    if not path:
        raise CheckSkipped("no --checkpoint given (or $DEEPFIN_CKPT unset)")
    import numpy as np

    from chess_anti_engine.encoding.cboard_encode import encode_cboard
    from chess_anti_engine.inference import LocalModelEvaluator
    from chess_anti_engine.position import startpos
    from chess_anti_engine.uci.model_loader import _resolve_trainer_pt, load_model_from_checkpoint

    trainer_pt = _resolve_trainer_pt(Path(path))
    loader_log = io.StringIO()
    try:
        with contextlib.redirect_stdout(loader_log):
            model = load_model_from_checkpoint(str(path), device=device)
    except Exception as exc:
        raise CheckFailed(
            f"the engine's checkpoint loader refuses {trainer_pt.name}: {type(exc).__name__}: {exc}"
        ) from exc
    report = getattr(model, "tolerant_load_report", None)
    if report is None:
        raise CheckFailed("the checkpoint loader returned no load report")
    uninitialised = [*report.missing, *report.shape_skipped]
    if uninitialised:
        raise CheckFailed(
            f"{len(uninitialised)} model tensor(s) left at random initialisation by the engine's "
            f"tolerant loader (missing {list(report.missing)[:3]}, shape-skipped "
            f"{list(report.shape_skipped)[:3]}); the engine would play a partly random net"
        )
    notes = [
        line.strip() for line in loader_log.getvalue().splitlines()
        if line.strip().startswith("[uci-load]") and "Tolerant load" not in line
    ]
    if report.compile_prefix_normalized:
        notes.append("torch.compile _orig_mod. key prefix normalised")
    if report.unexpected:
        notes.append(f"{len(report.unexpected)} checkpoint tensor(s) not used by the model")
    history = str(getattr(model, "input_history_encoding", "legacy"))
    features = str(getattr(model, "input_extra_features", "v1"))
    x = encode_cboard(
        startpos().cboard(),
        input_history_encoding=history, input_extra_features=features,
    )[None].astype(np.float32)
    factory = LocalModelEvaluator if evaluator_factory is None else evaluator_factory
    evaluator = factory(model, device=device)
    policy, wdl = evaluator.evaluate_encoded(x)
    policy, wdl = np.asarray(policy, dtype=np.float64), np.asarray(wdl, dtype=np.float64)
    if not (np.isfinite(policy).all() and np.isfinite(wdl).all()):
        raise CheckFailed("forward pass on the start position produced non-finite outputs")
    # parameters() de-duplicates tied tensors (one Smolgen weight, many keys).
    n_params = sum(p.numel() for p in model.parameters())
    detail = (f"{trainer_pt.name}: {type(model).__name__}, {n_params:,} params, every model "
              f"tensor loaded; input {x.shape[1]} planes ({history}/{features}); forward finite "
              f"on {device}")
    if notes:
        detail += "; loader notes: " + " | ".join(notes)
    return detail


def _probe_wdl_c(syzygy_path: str, fen: str) -> int:
    """WDL from the C prober the engine plays with (root shortcut ``uci/tb_root.py``,
    leaf and root-eval overrides ``uci/tb_leaf.py``)."""
    from chess_anti_engine.tb import _tb_ext
    from chess_anti_engine.uci import tb_root

    try:
        tb_root.load(syzygy_path)
    except tb_root.RootTablebaseError as exc:
        raise CheckFailed(f"the C tablebase prober refuses {syzygy_path!r}: {exc}") from exc
    got = _tb_ext.probe_wdl_fen(fen)
    if got is None:
        raise CheckFailed(f"the C tablebase prober has no table for {fen}")
    return int(got)


def _probe_wdl(syzygy_path: str, fen: str) -> int:
    """The self-check's probe: the C prober (`_probe_wdl_c`, looked up at
    call time), whose answers `check_syzygy` compares with the known values in
    SYZYGY_CASES / SYZYGY_LARGER_CASES. (It used to be compared with
    python-chess's prober too; the self-check runs without python-chess now,
    #1831, and the known values are the independent reference.)"""
    return _probe_wdl_c(syzygy_path, fen)


SYZYGY_VALIDATE_TIMEOUT_S = 600.0
# The checksum line names EVERY bad or unverified file; it is not cut at 400.
SYZYGY_CHECKSUM_DETAIL_LIMIT = 200_000


def validate_tables_subprocess(
    path: str, timeout_s: float = SYZYGY_VALIDATE_TIMEOUT_S, *,
    command: Sequence[str] | None = None,
) -> str:
    """Initialise every table of ``path`` in a CHILD process, as the engine
    does at ``setoption name SyzygyPath``. A corrupt table that would crash
    the engine then crashes the child, and the check names the last table it
    attempted instead of taking the self-check down."""
    from chess_anti_engine.uci import tb_root

    def _last_started(lines: Sequence[str]) -> str:
        started = [ln for ln in lines if ln.startswith(tb_root.VALIDATE_START)]
        return started[-1].removeprefix(tb_root.VALIDATE_START) if started else "(none started)"

    try:
        proc = subprocess.run(
            [*(command or (sys.executable, "-m", "chess_anti_engine.uci.tb_root")), path],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        # run() killed the child; what it printed so far is in exc.stdout
        # (bytes even with text=True). Name the table it hung on, as for a crash.
        raw = cast(Any, exc.stdout) or b""  # typed bytes; a str is tolerated too
        partial = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        raise CheckFailed(
            f"table validation hung (no result within {timeout_s:g} s, child killed) while "
            f"initialising table {_last_started(partial.splitlines())}: that file is likely "
            "corrupt; replace it (verify the set with --syzygy-checksums)"
        ) from exc
    lines = proc.stdout.splitlines()
    ok = [ln for ln in lines if ln.startswith(tb_root.VALIDATE_OK)]
    failed = [ln for ln in lines if ln.startswith(tb_root.VALIDATE_FAIL)]
    if proc.returncode == 0 and ok:
        return ok[-1].removeprefix(tb_root.VALIDATE_OK)
    if failed:
        raise CheckFailed("table validation: " + failed[-1].removeprefix(tb_root.VALIDATE_FAIL))
    last = _last_started(lines)
    tail = _one_line(proc.stderr.strip().splitlines()[-1]) if proc.stderr.strip() else ""
    raise CheckFailed(
        f"table validation crashed (exit {proc.returncode}) while initialising table {last}: "
        f"that file is corrupt; replace it (verify the set against published checksums)"
        + (f"; stderr: {tail}" if tail else "")
    )


def _checksum_progress(stream: Any) -> Callable[[int, int, int, int], None]:
    start = time.monotonic()

    def report(done: int, total: int, done_b: int, total_b: int) -> None:
        elapsed = max(time.monotonic() - start, 1e-9)
        pct = 100.0 * done_b / total_b if total_b else 100.0
        stream.write(
            f"syzygy-checksums: {done_b / 1e9:.1f}/{total_b / 1e9:.1f} GB ({pct:.0f}%), "
            f"{done}/{total} files, {done_b / 1e6 / elapsed:.0f} MB/s\n")
        stream.flush()

    return report


def check_syzygy_checksums(
    path: str | None, lists: Sequence[str] = (), *, enabled: bool = True,
    require: bool = False, threads: int = 4, progress_stream: Any = None,
) -> str:
    """Hash every ``.rtbw`` / ``.rtbz`` in ``path`` against a checksum list.

    The only defence against corruption inside a table's compressed data,
    which the header validation of ``check_syzygy`` cannot see. Lists: the
    explicit ``lists`` if given, else ``*.md5`` / ``checksum*`` / ``md5`` /
    ``sha256`` files in the directories, else the shipped standard 3-4-5-6-man
    manifest (``chess_anti_engine/tb/checksums.py``).

    FAIL: a mismatch, an unreadable table file, or a list that does not parse
    completely. Otherwise any table file no list covers -- or verification
    turned off -- is ``NOT VERIFIED``: a SKIP that names every such file, or a
    FAIL with ``require`` (``--syzygy-require-checksums``, for event preflight).
    """
    if not path:
        raise CheckSkipped("no --syzygy path given")
    if not enabled:
        msg = "NOT VERIFIED: checksum verification turned off (--no-syzygy-checksums)"
        if require:
            raise CheckFailed(msg + " and --syzygy-require-checksums given")
        raise CheckSkipped(msg)
    from chess_anti_engine.tb import checksums

    dirs = [d.strip() for d in path.split(os.pathsep) if d.strip()]
    absent = [d for d in dirs if not Path(d).is_dir()]
    if not dirs or absent:
        raise CheckFailed(f"Syzygy directories do not exist: {absent or path!r}")
    merged, origin = checksums.resolve_lists(dirs, lists)
    stream = progress_stream if progress_stream is not None else sys.stderr
    report = checksums.verify(dirs, merged, origin, threads=threads,
                              progress=_checksum_progress(stream))
    detail = checksums.describe(report)
    if report.files == 0:
        raise CheckFailed(f"no .rtbw/.rtbz table files under {dirs}")
    if report.failed:
        raise CheckFailed(detail)
    if report.unverified:
        if require:
            raise CheckFailed(detail + " (--syzygy-require-checksums)")
        raise CheckSkipped(detail)
    return detail


def check_syzygy(
    path: str | None, *, probe: Callable[[str, str], int] = _probe_wdl,
    validate: Callable[[str], str] | None = None,
) -> str:
    """``validate`` defaults to :func:`validate_tables_subprocess` whenever
    ``probe`` is the real prober (tests that inject a fake ``probe`` probe
    stand-in files no real prober could load)."""
    if not path:
        raise CheckSkipped("no --syzygy path given")
    dirs = [d.strip() for d in path.split(os.pathsep) if d.strip()]
    absent = [d for d in dirs if not Path(d).is_dir()]
    if not dirs or absent:
        raise CheckFailed(f"Syzygy directories do not exist: {absent or path!r}")
    tables = {f.name for d in dirs for f in Path(d).iterdir() if f.suffix == ".rtbw"}
    if not tables:
        raise CheckFailed(f"no .rtbw (WDL) tables under {dirs}")
    if validate is None and probe is _probe_wdl:
        validate = validate_tables_subprocess
    validated = validate(path) if validate is not None else None

    def _probe(fen: str, want: int) -> None:
        try:
            got = probe(path, fen)
        except CheckFailed:
            raise
        except Exception as exc:
            raise CheckFailed(f"probe failed for {fen}: {type(exc).__name__}: {exc}") from exc
        if got != want:
            raise CheckFailed(f"WDL for {fen}: C prober {got}, expected {want}"
                              if probe is _probe_wdl else f"WDL for {fen} = {got}, expected {want}")

    for fen, want in SYZYGY_CASES:
        _probe(fen, want)
    probed = [f"{len(SYZYGY_CASES)} known 3-man positions"]
    skipped = []
    for men, table, fen, want in SYZYGY_LARGER_CASES:
        if f"{table}.rtbw" in tables:
            _probe(fen, want)
            probed.append(f"{men}-man {table}")
        else:
            skipped.append(f"{men}-man ({table}.rtbw not in the path)")
    detail = (f"{len(dirs)} director{'y' if len(dirs) == 1 else 'ies'}, {len(tables)} WDL tables; "
              f"probe correctly: {', '.join(probed)}")
    if validated is not None:
        detail += f"; every table initialised in a child process ({validated})"
    if skipped:
        detail += f"; not probed: {', '.join(skipped)}"
    if probe is _probe_wdl:
        from chess_anti_engine.uci import tb_root

        loaded = tb_root.loaded()
        if loaded is not None:
            detail += f"; root prober {loaded.describe()}"
            if loaded.n_dtz < loaded.n_wdl:
                detail += f" ({loaded.n_wdl - loaded.n_dtz} WDL tables without DTZ)"
    return detail


def _write_tiny_checkpoint(directory: Path) -> Path:
    import torch

    ckpt_dir = directory / "checkpoint_000000"
    ckpt_dir.mkdir()
    torch.save({"model": _tiny_model().state_dict(), "step": 0}, ckpt_dir / "trainer.pt")
    (directory / "params.json").write_text(
        json.dumps({"model": "tiny", "input_extra_features": "v2_threats"}), encoding="utf-8",
    )
    return ckpt_dir


def uci_mode(opts: SelfcheckOptions) -> str:
    """Which engine configuration the UCI component exercises, in words."""
    flags = " ".join(opts.engine_args)
    given = f" with engine flags `{flags}`" if flags else ""
    if opts.fast:
        return (f"fast: --no-compile{given} (does NOT cover the default compiled play path: "
                "no bucket padding, warm-up or shape check; run without --fast before an event)")
    if "--no-compile" in opts.engine_args:
        return f"operator flags{given}"
    return f"default play path, torch.compile on{given}"


def engine_command(checkpoint: str, opts: SelfcheckOptions, compile_cache_dir: str) -> list[str]:
    """The engine invocation: the operator's flags, plus a private compile cache.

    ``--compile-cache-dir`` comes first so an operator-supplied one (in
    ``engine_args``) wins; otherwise the selfcheck never writes into a shared
    production cache.
    """
    cmd = [sys.executable, "-u", "-m", "chess_anti_engine.uci", "--checkpoint", checkpoint,
           "--compile-cache-dir", compile_cache_dir]
    if len(opts.devices) > 1:
        cmd += ["--devices", ",".join(opts.devices)]
    elif opts.devices:
        cmd += ["--device", opts.devices[0]]
    cmd += list(opts.engine_args)
    if opts.fast:
        cmd.append("--no-compile")
    return cmd


def _failure_lines(lines: Sequence[str]) -> list[str]:
    return [ln for ln in lines if any(m in ln for m in UCI_FAILURE_MARKERS)]


_EXC_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt): ")


def _failure_reason(lines: Sequence[str]) -> str:
    """The engine's own failure line plus the root cause from its traceback.

    Strict startup prints only the outermost exception ("evaluator warmup
    failed at batch=1"); the cause an operator can act on (e.g. a libstdc++
    mismatch inside torch.compile) is the first exception line of the logged
    traceback.
    """
    marked = _failure_lines(lines)
    exc_lines = list(dict.fromkeys(ln.strip() for ln in lines if _EXC_LINE.match(ln.strip())))
    parts = [marked[-1].strip()] if marked else []
    if exc_lines and (not parts or exc_lines[0] not in parts[0]):
        parts.append("cause: " + exc_lines[0])
    if not parts:  # e.g. an argparse error for a flag the engine does not accept
        tail = [ln.strip() for ln in lines if ln.strip()]
        parts = tail[-1:]
    return _one_line("; ".join(parts), 600) if parts else ""


class _Transcript:
    """Pump the engine's merged stdout/stderr, keeping every line."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.lines: list[str] = []
        self._q: queue.Queue[str | None] = queue.Queue()
        self._proc = proc
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self._proc.stdout is not None
        for line in iter(self._proc.stdout.readline, ""):
            self._q.put(line.rstrip("\n"))
        self._q.put(None)

    def read_until(self, token: str, timeout_s: float) -> list[str]:
        got: list[str] = []
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no {token!r} within {timeout_s:g}s")
            try:
                line = self._q.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError(f"engine exited before {token!r}")
            self.lines.append(line)
            got.append(line)
            if line.split(maxsplit=1)[:1] == [token]:
                return got

    def drain(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                line = self._q.get(timeout=0.2)
            except queue.Empty:
                if self._proc.poll() is not None:
                    return
                continue
            if line is None:
                return
            self.lines.append(line)


def check_uci(
    opts: SelfcheckOptions,
    *, command: Callable[[str, SelfcheckOptions, str], list[str]] = engine_command,
) -> str:
    from chess_anti_engine.position import startpos
    from chess_anti_engine.uci.subprocess_client import send_line

    compiled = not opts.fast and "--no-compile" not in opts.engine_args
    timeout = opts.uci_timeout_s or (UCI_TIMEOUT_COMPILED_S if compiled else UCI_TIMEOUT_FAST_S)
    with tempfile.TemporaryDirectory(prefix="deepfin-selfcheck-") as tmp:
        ckpt = opts.checkpoint or str(_write_tiny_checkpoint(Path(tmp)))
        label = "given checkpoint" if opts.checkpoint else "random-weight tiny net"
        cache = str(Path(tmp) / "engine_cache")
        started = time.monotonic()
        proc = subprocess.Popen(
            command(ckpt, opts, cache), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        out = _Transcript(proc)
        lines: list[str] = []
        try:
            send_line(proc, "uci")
            out.read_until("uciok", timeout)
            if opts.syzygy_path:
                send_line(proc, f"setoption name SyzygyPath value {opts.syzygy_path}")
            send_line(proc, "isready")
            out.read_until("readyok", timeout)
            send_line(proc, "ucinewgame")
            send_line(proc, "position startpos")
            send_line(proc, f"go nodes {UCI_GO_NODES}")
            lines = out.read_until("bestmove", timeout)
            send_line(proc, "quit")
            proc.wait(timeout=30)
            out.drain()
        except (TimeoutError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            out.drain()
            reason = _failure_reason(out.lines) or str(exc)
            raise CheckFailed(
                f"engine ({uci_mode(opts)}) failed before bestmove, exit {proc.returncode}: {reason}"
            ) from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        bad = _failure_lines(out.lines)
        if bad:
            raise CheckFailed(f"engine ({uci_mode(opts)}) reported: {_failure_reason(out.lines)}")
        token = next(ln for ln in lines if ln.split()[:1] == ["bestmove"]).split()[1]
        if token not in startpos().legal_moves():
            raise CheckFailed(f"bestmove {token!r} is not legal in the start position")
        if proc.returncode != 0:
            raise CheckFailed(f"engine exited {proc.returncode} after quit")
        gc_lines = [ln for ln in out.lines if ln.startswith(GC_POLICY_MARKER)]
        if not gc_lines:
            raise CheckFailed(
                f"engine ({uci_mode(opts)}) never printed {GC_POLICY_MARKER!r}: its garbage-"
                "collector policy (uci/gc_policy.py) was not installed"
            )
        gc_problem = gc_policy.status_problem(gc_lines[0])
        if gc_problem is not None:
            raise CheckFailed(
                f"engine ({uci_mode(opts)}) printed its garbage-collector policy as not "
                f"installed (uci/gc_policy.py): {gc_problem}"
            )
        gc_note = gc_lines[0][len("info string "):].strip()
        warm_note = ""
        if compiled:
            verified = [ln for ln in out.lines if ln.startswith(WARMUP_VERIFIED_MARKER)]
            if not verified:
                raise CheckFailed(
                    f"engine ({uci_mode(opts)}) never printed {WARMUP_VERIFIED_MARKER!r}: "
                    "the compiled path did not run (or did not verify) its bucket warm-up"
                )
            cold = [ln for ln in out.lines if FIRST_SEEN_SHAPE_MARKER in ln]
            if cold:
                raise CheckFailed(
                    f"engine ({uci_mode(opts)}) met a batch shape its warm-up missed: {cold[0].strip()}"
                )
            warm_note = (f", bucket warm-up verified on {len(verified)} evaluator(s), "
                         "no shape first met after it")
        return (f"uci/uciok, isready/readyok, go nodes {UCI_GO_NODES} -> bestmove {token} "
                f"({label}, {uci_mode(opts)}{warm_note}, "
                f"{time.monotonic() - started:.1f}s, subprocess); {gc_note}")


# ── driver ─────────────────────────────────────────────────────────────────


def run_selfcheck(opts: SelfcheckOptions) -> list[CheckResult]:
    results = [
        _run_check("python", check_python),
        _run_check("torch", lambda: check_torch(opts.devices)),
        _run_check("extensions", check_extensions),
        _run_check("freshness", check_freshness),
        _run_check("encoder", check_encoder),
        _run_check("movegen", check_movegen),
    ]
    torch_ok = results[1].status == "PASS"
    try:
        devices = resolve_devices(opts.devices) if torch_ok else list(opts.devices) or ["cpu"]
    except Exception:
        devices = ["cpu"]
    results += [
        # The search check exercises the C tree, not the accelerator; CPU keeps
        # it independent of the torch/CUDA result above.
        _run_check("search", lambda: check_search("cpu")),
        _run_check("checkpoint", lambda: check_checkpoint(opts.checkpoint, devices[0])),
    ]
    # A failed checksum check must stop both table-loading routes. SKIP keeps
    # the explicit NOT VERIFIED policy (including --no-syzygy-checksums).
    checksum_result = _run_check("syzygy-checksums", lambda: check_syzygy_checksums(
        opts.syzygy_path, opts.syzygy_checksums, enabled=opts.verify_syzygy_checksums,
        require=opts.require_syzygy_checksums, threads=opts.syzygy_checksum_threads,
    ), limit=SYZYGY_CHECKSUM_DETAIL_LIMIT)
    results.append(checksum_result)
    checksums_failed = checksum_result.status == "FAIL"
    if checksums_failed:
        results.append(CheckResult(
            "syzygy", "SKIP", "blocked by syzygy-checksums FAIL; tables were not probed",
        ))
    else:
        results.append(_run_check("syzygy", lambda: check_syzygy(opts.syzygy_path)))
    if opts.run_uci:
        if checksums_failed:
            results.append(CheckResult(
                "uci", "SKIP", "blocked by syzygy-checksums FAIL; UCI subprocess was not started",
            ))
        else:
            results.append(_run_check("uci", lambda: check_uci(opts)))
    else:
        results.append(CheckResult("uci", "SKIP", "--no-uci given"))
    return results


def overall(results: Sequence[CheckResult]) -> Status:
    return "FAIL" if any(r.status == "FAIL" for r in results) else "PASS"


def skipped(results: Sequence[CheckResult]) -> list[str]:
    return [r.name for r in results if r.status == "SKIP"]


def summary_line(results: Sequence[CheckResult], mode: str | None) -> str:
    parts = []
    if mode is not None:
        parts.append(f"uci: {mode}")
    names = skipped(results)
    if names:
        parts.append(f"{len(names)} skipped: {', '.join(names)}")
    tail = f" ({'; '.join(parts)})" if parts else ""
    return f"SELFCHECK {overall(results)}{tail}"


def format_text(results: Sequence[CheckResult], mode: str | None = None) -> str:
    width = max(len(r.name) for r in results)
    lines = [f"{r.status:<4}  {r.name:<{width}}  {r.detail}" for r in results]
    lines.append(summary_line(results, mode))
    return "\n".join(lines)


def format_json(results: Sequence[CheckResult], mode: str | None = None) -> str:
    return json.dumps(
        {
            "overall": overall(results),
            "skipped": skipped(results),
            "uci_mode": mode,
            "results": [asdict(r) for r in results],
        },
        indent=2,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="deepfin --selfcheck",
        allow_abbrev=False,  # an abbreviation must not swallow an engine flag
        description="Verify a DeepFin engine install: interpreter, torch/GPU, C extensions "
                    "(ABI, staleness, behaviour), optional checkpoint and Syzygy, and a UCI "
                    "exchange with the engine's real flags. Any argument not listed here is "
                    "passed to the engine subprocess unchanged (e.g. --hash 256). "
                    "Exit 0 only if nothing FAILs.",
    )
    p.add_argument("--selfcheck", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--json", action="store_true", help="print results as JSON")
    p.add_argument("--checkpoint", default=os.environ.get("DEEPFIN_CKPT"),
                   help="network to verify (trainer.pt or checkpoint dir; default $DEEPFIN_CKPT). "
                        "Without one the checkpoint check is SKIP and the UCI exchange uses a "
                        "random-weight tiny net")
    p.add_argument("--syzygy", dest="syzygy_path", default=None,
                   help="Syzygy directories, os.pathsep-separated; probed directly and given "
                        "to the engine as SyzygyPath")
    p.add_argument("--syzygy-checksums", dest="syzygy_checksums", action="append", default=None,
                   metavar="LIST",
                   help="checksum list (md5sum/sha256sum format) to verify every Syzygy file "
                        "against; repeatable; 'builtin' = the shipped standard 3-4-5-6-man "
                        "manifest. Default: lists found in the --syzygy directories, else builtin")
    p.add_argument("--syzygy-require-checksums", dest="require_syzygy_checksums",
                   action="store_true",
                   help="FAIL (not SKIP) when any Syzygy file is NOT VERIFIED by a checksum "
                        "list; use for event preflight")
    p.add_argument("--no-syzygy-checksums", dest="verify_syzygy_checksums", action="store_false",
                   help="skip the Syzygy checksum pass (reported as NOT VERIFIED)")
    p.add_argument("--syzygy-checksum-threads", dest="syzygy_checksum_threads", type=int,
                   default=4, help="files hashed in parallel (default 4; disk-bound)")
    p.add_argument("--device", default="auto", help="cpu|cuda|cuda:N (default: auto)")
    p.add_argument("--devices", default=None,
                   help="comma-separated device list for multi-GPU hosts; overrides --device")
    p.add_argument("--fast", action="store_true",
                   help="run the UCI exchange with --no-compile (seconds instead of a cold "
                        "torch.compile); the verdict then does not cover the default play path")
    p.add_argument("--uci-timeout", dest="uci_timeout_s", type=float, default=None,
                   help=f"seconds to wait for each UCI reply (default {UCI_TIMEOUT_COMPILED_S:.0f} "
                        f"compiled, {UCI_TIMEOUT_FAST_S:.0f} with --no-compile)")
    p.add_argument("--no-uci", dest="run_uci", action="store_false",
                   help="skip the subprocess UCI exchange")
    return p


def parse_options(argv: Sequence[str]) -> tuple[SelfcheckOptions, bool]:
    args, engine_args = build_parser().parse_known_args(list(argv))
    if args.devices:
        devices = tuple(d.strip() for d in str(args.devices).split(",") if d.strip())
    elif args.device and args.device != "auto":
        devices = (str(args.device),)
    else:
        devices = ()
    opts = SelfcheckOptions(
        checkpoint=args.checkpoint, syzygy_path=args.syzygy_path,
        devices=devices, run_uci=bool(args.run_uci),
        engine_args=tuple(engine_args), fast=bool(args.fast),
        uci_timeout_s=args.uci_timeout_s,
        syzygy_checksums=tuple(args.syzygy_checksums or ()),
        verify_syzygy_checksums=bool(args.verify_syzygy_checksums),
        require_syzygy_checksums=bool(args.require_syzygy_checksums),
        syzygy_checksum_threads=int(args.syzygy_checksum_threads),
    )
    return opts, bool(args.json)


def main(argv: Sequence[str] | None = None) -> int:
    opts, as_json = parse_options(sys.argv[1:] if argv is None else list(argv))
    # Library chatter (e.g. the C tree's one-time stderr notice) stays off stdout.
    with contextlib.redirect_stdout(sys.stderr):
        results = run_selfcheck(opts)
    mode = uci_mode(opts) if opts.run_uci else None
    print(format_json(results, mode) if as_json else format_text(results, mode), flush=True)
    return 0 if overall(results) == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
