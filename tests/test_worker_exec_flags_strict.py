"""`self_update` and `stockfish_from_server` make the worker run code the
server sends. A quoted "false" in worker.yaml must not enable them."""

from __future__ import annotations

import argparse

import pytest

from chess_anti_engine.worker import _merge_cli_with_yaml_defaults


class _Args(argparse.Namespace):
    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


def _ns() -> _Args:
    ns = _Args()
    ns.allow_cleartext_http = False
    ns.self_update = False
    ns.stockfish_from_server = False
    return ns


_URL = "http://127.0.0.1:45453"


@pytest.mark.parametrize("flag", ["self_update", "stockfish_from_server"])
@pytest.mark.parametrize("spelling", ["false", "no", "off", "0", 0])
def test_a_non_boolean_spelling_is_refused_not_enabled(flag: str, spelling: object) -> None:
    """THE REPRO. Pre-fix, `bool("false")` turned the flag ON."""
    ns = _ns()
    with pytest.raises(ValueError, match="must be a boolean"):
        _merge_cli_with_yaml_defaults(ns, {"server_url": _URL, flag: spelling})
    assert getattr(ns, flag) is False


@pytest.mark.parametrize("flag", ["self_update", "stockfish_from_server"])
def test_real_booleans_and_absence_still_work(flag: str) -> None:
    ns = _ns()
    _merge_cli_with_yaml_defaults(ns, {"server_url": _URL, flag: True})
    assert getattr(ns, flag) is True
    for cfg_value in (False, None):
        ns = _ns()
        _merge_cli_with_yaml_defaults(ns, {"server_url": _URL, flag: cfg_value})
        assert getattr(ns, flag) is False
    ns = _ns()
    _merge_cli_with_yaml_defaults(ns, {"server_url": _URL})
    assert getattr(ns, flag) is False


@pytest.mark.parametrize("flag", ["self_update", "stockfish_from_server"])
def test_the_cli_flag_still_wins(flag: str) -> None:
    ns = _ns()
    setattr(ns, flag, True)
    _merge_cli_with_yaml_defaults(ns, {"server_url": _URL, flag: False})
    assert getattr(ns, flag) is True
