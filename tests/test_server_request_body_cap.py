"""Request bodies are bounded BEFORE the route reads them -- and so before auth.

FastAPI reads the whole body (multipart spooled to a temp file, JSON into
memory) before it resolves any dependency, including authentication. Every
in-route size bound therefore ran after the bytes had already landed, and an
UNAUTHENTICATED client could make the server spool a body of any size.
`_RequestBodyCap` refuses over-cap bodies at the ASGI layer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tests.test_server_upload_lock_off_event_loop import (
    _build_zarr_tar,
    _headers,
    _sample,
    _seed_user,
)


@pytest.fixture
def spooled(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Bytes Starlette's multipart parser writes into its spool files."""
    import starlette.formparsers as fp

    counter = {"bytes": 0}
    real = fp.SpooledTemporaryFile

    class _Counting(real):  # type: ignore[misc, valid-type]
        def write(self, data):  # type: ignore[override]
            counter["bytes"] += len(data)
            return super().write(data)

    monkeypatch.setattr(fp, "SpooledTemporaryFile", _Counting)
    return counter


def _client(root: Path, **kwargs):
    from fastapi.testclient import TestClient

    from chess_anti_engine.server.app import create_app

    root.mkdir(parents=True, exist_ok=True)
    _seed_user(root)
    return TestClient(create_app(server_root=str(root), users_db="users.json", **kwargs))


_NO_AUTH = {k: v for k, v in _headers().items() if k != "Authorization"}
_MIB = 1024 * 1024


@pytest.mark.parametrize("path", ["/v1/upload_shard", "/v1/trials/t1/upload_shard"])
def test_an_unauthenticated_oversized_upload_is_refused_without_spooling(
    tmp_path: Path, spooled: dict[str, int], path: str,
) -> None:
    """THE REPRO. Pre-fix: 401, with all 8 MiB spooled first."""
    client = _client(tmp_path / "s", max_upload_mb=1)
    r = client.post(
        path,
        files={"file": ("x.zarr.tar", b"\0" * (8 * _MIB), "application/octet-stream")},
        headers=_NO_AUTH,
    )
    assert r.status_code == 413, (r.status_code, r.text)
    assert spooled["bytes"] == 0


def test_a_chunked_body_without_content_length_is_cut_off_at_the_cap(
    tmp_path: Path, spooled: dict[str, int],
) -> None:
    client = _client(tmp_path / "s", max_upload_mb=1)
    boundary = "capboundary"
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"x.zarr.tar\"\r\nContent-Type: application/octet-stream\r\n\r\n"
    ).encode()

    def _stream():
        yield head
        for _ in range(16):
            yield b"\0" * (256 * 1024)
        yield f"\r\n--{boundary}--\r\n".encode()

    r = client.post(
        "/v1/upload_shard",
        content=_stream(),
        headers={**_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 413, (r.status_code, r.text)
    assert spooled["bytes"] <= 2 * _MIB + 256 * 1024


def test_a_legitimate_upload_is_unaffected(tmp_path: Path) -> None:
    client = _client(tmp_path / "s")
    tar = _build_zarr_tar(
        tmp_path / "t", samples=[_sample(0), _sample(1)],
        model_sha256=hashlib.sha256(b"m").hexdigest(),
    )
    r = client.post(
        "/v1/upload_shard",
        files={"file": ("a.zarr.tar", tar, "application/octet-stream")},
        headers=_headers(),
    )
    assert r.status_code == 200, r.text
    assert r.json()["stored"] is True


def test_an_unauthenticated_oversized_json_post_is_refused(tmp_path: Path) -> None:
    client = _client(tmp_path / "s")
    big = b'{"sha256": "' + b"0" * (2 * _MIB) + b'"}'
    r = client.post(
        "/v1/report_bad_shard", content=big,
        headers={**_NO_AUTH, "Content-Type": "application/json"},
    )
    assert r.status_code == 413, (r.status_code, r.text)
    # Under the cap the request reaches auth as before.
    small = client.post("/v1/report_bad_shard", json={"sha256": "0" * 64}, headers=_NO_AUTH)
    assert small.status_code == 401


def test_a_disabled_route_cap_keeps_the_generic_cap_out_of_the_way(tmp_path: Path) -> None:
    """`seed_dole_max_body_bytes <= 0` already means "no body cap" there."""
    client = _client(tmp_path / "s", seed_dole_max_body_bytes=0)
    big = b'{"sha256": "' + b"0" * (2 * _MIB) + b'"}'
    r = client.post(
        "/v1/report_bad_shard", content=big,
        headers={**_NO_AUTH, "Content-Type": "application/json"},
    )
    assert r.status_code == 401, (r.status_code, r.text)


def test_the_cap_admits_exactly_what_the_route_admits(tmp_path: Path) -> None:
    """A payload of exactly `max_upload_mb` must reach the route (which then
    applies its own `n > max_bytes` rule), so the multipart slack is real."""
    client = _client(tmp_path / "s", max_upload_mb=1)
    r = client.post(
        "/v1/upload_shard",
        files={"file": ("x.zarr.tar", b"\0" * _MIB, "application/octet-stream")},
        headers=_headers(),
    )
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json().get("rejected") is True  # not a tar: rejected BY THE ROUTE


def test_an_oversized_arena_result_gets_the_terminal_answer_not_413(tmp_path: Path) -> None:
    """The arena route's protocol: a permanently refused result is a 200 with
    `terminal: true`, the ONLY answer that makes the worker move the file out
    of its timestamp-ordered retry queue. A 413 would wedge the queue head
    forever (Codex review of #1606)."""
    import json

    client = _client(tmp_path / "s", arena_max_body_bytes=1024)
    big = json.dumps({"pad": "x" * 4096}).encode()
    r = client.post(
        "/v1/upload_arena_result", content=big,
        headers={**_NO_AUTH, "Content-Type": "application/json"},
    )
    assert r.status_code == 200, (r.status_code, r.text)
    body = r.json()
    assert body["terminal"] is True
    assert body["rejected"] is True
    assert body["reason_code"] == "arena_body_too_large"


def test_an_arena_result_between_the_route_cap_and_the_raw_cap_reaches_the_route(
    tmp_path: Path,
) -> None:
    """Under 2x the route cap the route itself answers (here: auth first)."""
    import json

    client = _client(tmp_path / "s", arena_max_body_bytes=1024)
    mid = json.dumps({"pad": "x" * 1500}).encode()
    r = client.post(
        "/v1/upload_arena_result", content=mid,
        headers={**_NO_AUTH, "Content-Type": "application/json"},
    )
    assert r.status_code == 401, (r.status_code, r.text)
