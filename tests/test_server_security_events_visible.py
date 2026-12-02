"""Security events must be logged at a level uvicorn lets through.

`run_server.py` runs uvicorn with its stock LOGGING_CONFIG, which leaves
`chess_anti_engine.server` at effective WARNING with no handler of its own, so
INFO records from this package never reach `server.log` (measured: 167 MB of
log, zero INFO lines from this package). Account creation by an unknown client
was logged at INFO, i.e. invisible to the operator of an open server.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tests.test_seed_dole_claim_auth import _uvicorn_effective_level

_HEADERS = {"X-CAE-Worker-Version": "0.0.0", "X-CAE-Protocol-Version": "1"}


def _app(root: Path, *, self_register: bool):
    from chess_anti_engine.server.app import create_app

    return create_app(
        server_root=str(root), users_db="users.json",
        worker_self_register=self_register,
        worker_self_register_max_accounts=100 if self_register else None,
    )


def _records(caplog: pytest.LogCaptureFixture, needle: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if needle in r.getMessage()]


def test_account_creation_and_enabled_registration_reach_server_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi.testclient import TestClient

    floor = _uvicorn_effective_level("chess_anti_engine.server")
    with caplog.at_level(logging.DEBUG, logger="chess_anti_engine.server"):
        client = TestClient(_app(tmp_path, self_register=True), client=("203.0.113.7", 1))
        r = client.post(
            "/v1/report_bad_shard", json={"sha256": "0" * 64, "reason": "probe"},
            auth=("newcomer", "a-long-enough-password"), headers=_HEADERS,
        )
    assert r.status_code == 200, r.text
    created = _records(caplog, "registered new worker account")
    enabled = _records(caplog, "worker self-registration is ENABLED")
    assert len(created) == 1
    assert len(enabled) == 1
    for rec in (*created, *enabled):
        assert rec.levelno >= floor, (
            f"{rec.getMessage()!r} is logged at {rec.levelname}, below the "
            f"level uvicorn lets through ({logging.getLevelName(floor)})"
        )


def test_the_lan_default_start_adds_no_visible_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    floor = _uvicorn_effective_level("chess_anti_engine.server")
    with caplog.at_level(logging.DEBUG, logger="chess_anti_engine.server"):
        _app(tmp_path, self_register=False)
    disabled = _records(caplog, "worker self-registration is disabled")
    assert len(disabled) == 1
    assert disabled[0].levelno < floor


def test_the_registration_line_escapes_the_username(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The username is rendered with `%r`, so a CR/LF in it cannot forge a
    second log line. Asserted on the quoting, which holds for every name the
    username policy admits, too."""
    from fastapi.testclient import TestClient

    with caplog.at_level(logging.DEBUG, logger="chess_anti_engine.server"):
        client = TestClient(_app(tmp_path, self_register=True), client=("203.0.113.7", 1))
        r = client.post(
            "/v1/report_bad_shard", json={"sha256": "0" * 64, "reason": "probe"},
            auth=("newcomer", "a-long-enough-password"), headers=_HEADERS,
        )
    assert r.status_code == 200, r.text
    (created,) = _records(caplog, "registered new worker account")
    assert repr("newcomer") in created.getMessage()


def test_the_registration_race_loser_line_reaches_server_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi.testclient import TestClient

    from tests.test_worker_self_registration import _race

    floor = _uvicorn_effective_level("chess_anti_engine.server")
    client = TestClient(_app(tmp_path, self_register=True), client=("203.0.113.7", 1))
    with caplog.at_level(logging.DEBUG, logger="chess_anti_engine.server"):
        results = _race(client, "racer", [f"password-number-{i}" for i in range(6)])
    assert sum(1 for _, code in results if code == 200) == 1, results
    losers = _records(caplog, "lost the registration race")
    assert losers, "no race-loser line was logged"
    assert all(rec.levelno >= floor for rec in losers), [r.levelname for r in losers]
