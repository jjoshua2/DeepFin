"""``deepfin`` console-script entry point.

Kept import-light on purpose: ``uci/__main__.py`` imports torch and the C
extensions at module level, so a missing or broken extension used to end
``deepfin`` with a bare ImportError traceback — and made ``deepfin
--selfcheck`` unusable on exactly the install it exists to diagnose. Here the
self-check runs without importing the engine, and an engine import failure is
reported as a refusal with the fix.
"""
from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--selfcheck" in args:
        from chess_anti_engine.uci.selfcheck import main as selfcheck_main

        return selfcheck_main(args)
    try:
        # By name: uci/__main__.py hands `python -m` runs to this module, and a
        # static import back would be an import cycle.
        engine_main = importlib.import_module("chess_anti_engine.uci.__main__").main
    except ImportError as exc:
        from chess_anti_engine.uci.selfcheck import REBUILD_HINT

        print(
            f"deepfin: refusing to start: the engine cannot be imported ({exc}).\n"
            f"Fix: {REBUILD_HINT}. Diagnose with `deepfin --selfcheck`.",
            file=sys.stderr,
        )
        return 2
    if argv is not None:
        sys.argv = [sys.argv[0], *args]
    rc = engine_main()
    if argv is None and launched_as_engine_process():
        # The process IS the engine: leave without interpreter finalization
        # once `main` has stopped and joined everything it owns (#1739,
        # `leave_process`). A program that runs this entry in-process
        # (`scripts/closed_actor_uci.py`, test launchers) gets control back,
        # and so does any caller that passes an explicit ``argv``.
        importlib.import_module("chess_anti_engine.uci.__main__").leave_process(rc)
    return rc


#: `python -m <one of these>` starts the engine as the process itself.
_ENGINE_MODULES = ("chess_anti_engine.uci", "chess_anti_engine.uci.__main__",
                   "chess_anti_engine.uci.cli")


def launched_as_engine_process() -> bool:
    """True when this process was started AS the engine -- ``python [...] -m
    chess_anti_engine.uci`` or the ``deepfin`` console script -- read from
    the interpreter's own command line (``sys.orig_argv``), not from
    ``sys.argv`` (which ``runpy`` callers rewrite)."""
    orig = list(getattr(sys, "orig_argv", None) or [])
    i = 1
    while i < len(orig):
        arg = orig[i]
        if arg == "-m":
            return orig[i + 1:i + 2] != [] and orig[i + 1] in _ENGINE_MODULES
        if arg == "-c":
            return False
        if arg in ("-X", "-W"):  # interpreter options that take a value
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        name = arg.replace("\\", "/").rsplit("/", 1)[-1].lower()
        return name in ("deepfin", "deepfin.exe", "deepfin-script.py")
    return False


if __name__ == "__main__":
    raise SystemExit(main())
