"""Security-relevant events reach the operator at WARNING, sanitised, and a
client that triggers them at request rate cannot flood the log."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from chess_anti_engine.server.access import (
    BANS_FILENAME,
    DEFAULT_FAILED_AUTH_MAX_PER_WINDOW as LIMIT,
    BanList,
)
from chess_anti_engine.server.app import (
    SECURITY_EVENT_KIND_BUDGET,
    _event_field,
    _SecurityEventLog,
)
from chess_anti_engine.server.auth import UserRecord, hash_password, save_users

_HEADERS = {"X-CAE-Worker-Version": "0.0.0", "X-CAE-Protocol-Version": "1"}
_LOGGER = "chess_anti_engine.server"


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _events(caplog: pytest.LogCaptureFixture, kind: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if f"security event {kind}:" in r.getMessage()]


# --- the limiter ----------------------------------------------------------


def test_one_line_per_key_per_window_then_the_suppressed_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _Clock()
    log = _SecurityEventLog(logging.getLogger(_LOGGER), window_s=60, clock=clock)
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        assert log.emit("k", "a", "x=%s", 1) is True
        for _ in range(5):
            assert log.emit("k", "a", "x=%s", 1) is False
        clock.t += 61
        assert log.emit("k", "a", "x=%s", 1) is True
    lines = _events(caplog, "k")
    assert len(lines) == 2
    assert all(r.levelno == logging.WARNING for r in lines)
    assert "[5 similar suppressed]" in lines[1].getMessage()


def test_rotating_the_key_does_not_buy_more_lines(caplog: pytest.LogCaptureFixture) -> None:
    clock = _Clock()
    log = _SecurityEventLog(logging.getLogger(_LOGGER), window_s=60, clock=clock)
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        for i in range(SECURITY_EVENT_KIND_BUDGET + 30):
            log.emit("k", f"key-{i}", "n=%s", i)
        clock.t += 61
        log.emit("k", "late", "n=%s", -1)
    lines = _events(caplog, "k")
    assert len(lines) == SECURITY_EVENT_KIND_BUDGET + 1
    assert "[30 similar suppressed]" in lines[-1].getMessage()


def test_event_fields_cannot_forge_a_line() -> None:
    field = _event_field("evil\r\nFAKE: admin logged in\x1b[31m" + "x" * 1000)
    assert "\n" not in field
    assert "\r" not in field
    assert "\x1b" not in field
    assert len(field) < 400


# --- wired into the app ---------------------------------------------------


def _seed(root: Path, **creds: str) -> None:
    users = {}
    for name, pw in creds.items():
        salt, hsh, iters = hash_password(pw)
        users[name] = UserRecord(username=name, salt_b64=salt, hash_b64=hsh, iterations=iters)
    save_users(root / "users.json", users)


def _client(root: Path, **kwargs):
    from fastapi.testclient import TestClient

    from chess_anti_engine.server.app import create_app

    return TestClient(
        create_app(server_root=str(root), users_db="users.json", **kwargs),
        client=("203.0.113.7", 5555),
    )


def _ping(client, user: str, password: str):
    return client.post(
        "/v1/report_bad_shard", json={"sha256": "0" * 64, "reason": "probe"},
        auth=(user, password), headers=_HEADERS,
    )


def test_a_banned_identity_is_logged_once_not_per_request(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    _seed(tmp_path, spammer="spammer-password")
    bans = BanList(path=tmp_path / BANS_FILENAME)
    bans.usernames.add("spammer")
    bans.save()
    client = _client(tmp_path)
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        for _ in range(5):
            assert _ping(client, "spammer", "spammer-password").status_code == 403
    (line,) = _events(caplog, "auth_banned")
    assert line.levelno == logging.WARNING
    assert "'spammer'" in line.getMessage()


def test_the_failure_that_spends_the_budget_and_the_429s_are_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    _seed(tmp_path, known="known-password")
    client = _client(tmp_path)
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        for _ in range(LIMIT):
            assert _ping(client, "known", "wrong").status_code == 401
        assert _events(caplog, "auth_throttled") == []
        for _ in range(3):
            assert _ping(client, "known", "wrong").status_code == 429
    (spent,) = _events(caplog, "auth_budget_spent")
    assert "account budget" in spent.getMessage()
    assert len(_events(caplog, "auth_throttled")) == 1


def test_lease_refusals_are_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _seed(tmp_path, u="u-password")
    client = _client(tmp_path, require_worker_lease=True)
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        r = client.post(
            "/v1/upload_shard",
            files={"file": ("x.zarr.tar", b"junk", "application/octet-stream")},
            auth=("u", "u-password"), headers=_HEADERS,
        )
    assert r.status_code == 403, r.text
    (line,) = _events(caplog, "lease_refused")
    assert "require_worker_lease" in line.getMessage()


def test_a_quarantined_upload_is_logged_not_only_written_to_a_sidecar(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    _seed(tmp_path, u="u-password")
    client = _client(tmp_path)
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        r = client.post(
            "/v1/upload_shard",
            files={"file": ("x.zarr.tar", b"not a tar\nFAKE LINE", "application/octet-stream")},
            auth=("u", "u-password"), headers=_HEADERS,
        )
    assert r.json().get("rejected") is True, r.text
    (line,) = _events(caplog, "shard_quarantined")
    assert "\n" not in line.getMessage()
    assert "'u'" in line.getMessage()


def test_the_compat_gate_opening_is_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    _seed(tmp_path, u="u-password")
    client = _client(tmp_path)
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        client.post(
            "/v1/trials/t1/upload_shard",
            files={"file": ("x.zarr.tar", b"junk", "application/octet-stream")},
            auth=("u", "u-password"), headers=_HEADERS,
        )
    (line,) = _events(caplog, "compat_gate_open")
    assert line.levelno == logging.WARNING
    assert "enforcement is OPEN" in line.getMessage()


def test_a_bad_shard_report_reason_cannot_forge_a_log_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """`reason` and `shard_name` are free text from the request body; under `%s`
    a CR/LF in them wrote a second, forged server.log line."""
    _seed(tmp_path, u="u-password")
    client = _client(tmp_path)
    forged = "ok\r\nWARNING security event auth_banned: FORGED"
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        r = client.post(
            "/v1/report_bad_shard",
            json={"sha256": "0" * 64, "reason": forged, "shard_name": "a\nb"},
            auth=("u", "u-password"), headers=_HEADERS,
        )
    assert r.status_code == 200, r.text
    (line,) = [m for m in (rec.getMessage() for rec in caplog.records)
               if "worker reported bad shard" in m]
    assert "\n" not in line
    assert "\r" not in line
    assert repr(forged) in line
