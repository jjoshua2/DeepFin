"""Security events have a destination of their own: a 0600, size-rotated,
UTC-timestamped file next to `server.log`, which survives uvicorn's logging
config, and whose absence never stops the server."""

from __future__ import annotations

import logging
import os
import re
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from chess_anti_engine.server import app as app_mod

_LINE = re.compile(
    r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z WARNING "
    r"chess_anti_engine\.server\.security security event auth_banned: "
)
_REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _drop_security_handlers():
    yield
    logger = logging.getLogger(app_mod.SECURITY_EVENT_LOGGER)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_events_reach_the_file_under_uvicorns_real_logging_config(tmp_path: Path) -> None:
    """THE REPRO for "falls through to the last-resort handler".

    Run in a SUBPROCESS: pytest installs its own root handler, which is exactly
    how an in-process test of server logging passes with the bug present (the
    repo trap: `_log.info` never reaches server.log under uvicorn). The child
    builds the app, then lets `uvicorn.Config` apply uvicorn's real logging
    config -- the order `run_server.py` uses -- serves one request from a
    banned identity over a real socket, and exits. The parent reads the FILE.
    """
    script = textwrap.dedent(
        """
        import socket, sys, threading, time
        from pathlib import Path
        import httpx, uvicorn
        from chess_anti_engine.server.access import BANS_FILENAME, BanList
        from chess_anti_engine.server.app import create_app
        from chess_anti_engine.server.auth import UserRecord, hash_password, save_users

        root = Path(sys.argv[1])
        salt, hsh, iters = hash_password("spammer-password")
        save_users(root / "users.json", {"spammer": UserRecord(
            username="spammer", salt_b64=salt, hash_b64=hsh, iterations=iters)})
        bans = BanList(path=root / BANS_FILENAME)
        bans.usernames.add("spammer")
        bans.save()
        app = create_app(server_root=str(root), users_db="users.json")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info")
        server = uvicorn.Server(config)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started, "uvicorn did not start"
        r = httpx.post(
            f"http://127.0.0.1:{port}/v1/report_bad_shard",
            json={"sha256": "0" * 64, "reason": "probe"},
            auth=("spammer", "spammer-password"),
            headers={"X-CAE-Worker-Version": "0.0.0", "X-CAE-Protocol-Version": "1"},
        )
        assert r.status_code == 403, r.text
        server.should_exit = True
        t.join(timeout=30)
        import logging
        print("ROOT_HANDLERS", len(logging.getLogger().handlers))
        """
    )
    env = {**os.environ, "PYTHONPATH": str(_REPO), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True, text=True, timeout=120, env=env, cwd=str(_REPO), check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ROOT_HANDLERS 0" in proc.stdout, proc.stdout
    log_file = tmp_path / app_mod.SECURITY_EVENT_LOG_FILENAME
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert any(_LINE.match(line) for line in lines), lines
    assert _mode(log_file) == 0o600
    # Still mirrored to stderr (server.log is the server's redirected stderr),
    # now with a timestamp.
    assert any(_LINE.match(line) for line in proc.stderr.splitlines()), proc.stderr


def test_rotation_keeps_a_bounded_total_and_every_file_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_mod, "SECURITY_EVENT_LOG_MAX_BYTES", 2000)
    monkeypatch.setattr(app_mod, "SECURITY_EVENT_LOG_BACKUPS", 3)
    logger = app_mod.configure_security_event_log(tmp_path)
    for i in range(400):
        logger.warning("security event probe: line %d %s", i, "x" * 80)
    files = sorted(tmp_path.glob(app_mod.SECURITY_EVENT_LOG_FILENAME + "*"))
    assert len(files) == 4, [f.name for f in files]
    for f in files:
        assert _mode(f) == 0o600, (f.name, oct(_mode(f)))
        assert f.stat().st_size <= 2000 + 200


def test_an_existing_world_readable_log_is_made_private(tmp_path: Path) -> None:
    """`os.open(..., 0o600)` only sets the mode of a file it CREATES; a log
    left 0644 by an earlier server (or an operator's `touch`) keeps 0644
    unless the handler also fchmods it."""
    log_file = tmp_path / app_mod.SECURITY_EVENT_LOG_FILENAME
    log_file.write_text("older line\n", encoding="utf-8")
    log_file.chmod(0o644)
    logger = app_mod.configure_security_event_log(tmp_path)
    assert _mode(log_file) == 0o600
    logger.warning("security event probe: appended")
    assert log_file.read_text(encoding="utf-8").startswith("older line\n")


def test_reconfiguring_replaces_rather_than_stacks_handlers(tmp_path: Path) -> None:
    app_mod.configure_security_event_log(tmp_path / "a")
    logger = app_mod.configure_security_event_log(tmp_path / "b")
    assert len(logger.handlers) == 2  # stderr mirror + file


def test_an_unopenable_log_does_not_stop_the_server(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi.testclient import TestClient

    from chess_anti_engine.server.app import create_app

    root = tmp_path / "server"
    root.mkdir()
    # A DIRECTORY where the log file should be: opening it fails.
    (root / app_mod.SECURITY_EVENT_LOG_FILENAME).mkdir()
    with caplog.at_level(logging.WARNING, logger=app_mod.SECURITY_EVENT_LOGGER):
        app = create_app(server_root=str(root), users_db="users.json")
    warnings = [r for r in caplog.records if "security event log unavailable" in r.getMessage()]
    assert len(warnings) == 1
    assert TestClient(app).get("/v1/update_info").status_code == 200


def test_upload_name_and_declared_digest_cannot_forge_a_log_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The digest-mismatch line carries a client-chosen filename and header.
    A raw multipart body (not TestClient's encoder, which percent-escapes CR/LF)
    puts a lone LF and a terminal escape in the filename; both must come out
    escaped, on one line, and bounded in length."""
    from fastapi.testclient import TestClient

    from chess_anti_engine.server.app import create_app
    from chess_anti_engine.version import UPLOAD_CONTENT_SHA256_HEADER
    from tests.test_server_upload_lock_off_event_loop import _headers, _seed_user

    root = tmp_path / "server"
    root.mkdir()
    _seed_user(root)
    client = TestClient(create_app(server_root=str(root), users_db="users.json"))
    # ⚑ 3,000, not more: python-multipart (0.0.32, CI's pin) caps a part's
    # header at 4,224 bytes and answers 400 before any handler -- and before
    # any log line -- so a longer name tests the parser, not the escaping.
    name = "a\nFORGED \x1b[31m" + "n" * 3000 + ".zarr.tar"
    boundary = "forgeboundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
    ).encode() + b"abc" + f"\r\n--{boundary}--\r\n".encode()
    with caplog.at_level(logging.WARNING, logger="chess_anti_engine.server"):
        r = client.post(
            "/v1/upload_shard",
            content=body,
            headers={
                **_headers(),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                UPLOAD_CONTENT_SHA256_HEADER: "0" * 64 + "\x1b" + "f" * 3000,
            },
        )
    assert r.status_code == 422, r.text
    lines = [rec.getMessage() for rec in caplog.records if "digest mismatch" in rec.getMessage()]
    assert len(lines) == 1, [rec.getMessage() for rec in caplog.records]
    line = lines[0]
    assert "\n" not in line
    assert "\x1b" not in line
    assert "\\nFORGED \\x1b[31m" in line
    # Each caller-controlled field is cut to the event-field limit.
    cap = app_mod._SECURITY_EVENT_FIELD_CHARS
    name_field = line.split(" name=", 1)[1].split(": declared=", 1)[0]
    declared_field = line.split(": declared=", 1)[1].split(" received=", 1)[0]
    for field in (name_field, declared_field):
        assert field.endswith("...<truncated>'"), field[-40:]
        assert len(field) <= 2 * cap, len(field)
    assert "n" * (cap + 1) not in line
    assert "f" * (cap + 1) not in line
