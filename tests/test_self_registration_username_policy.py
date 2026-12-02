"""Self-registration must refuse usernames that cannot be one safe path
component or one log line.

With `worker_self_register` on, the username is chosen by an unknown client and
then used as a directory name (the per-user quarantine and arena buckets), a
key in `users.json`, and a `%s` argument in operator-facing warnings. Admin
accounts are created by the operator and are not affected; only a NEW account
created by trust-on-first-use is checked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from chess_anti_engine.server.auth import (
    MAX_USERNAME_LENGTH,
    InvalidUsername,
    UserRecord,
    check_new_username,
    hash_password,
    load_users,
    save_users,
)

_HEADERS = {"X-CAE-Worker-Version": "0.0.0", "X-CAE-Protocol-Version": "1"}
_PASSWORD = "a-long-enough-password"


def _client(root: Path):
    from fastapi.testclient import TestClient

    from chess_anti_engine.server.app import create_app

    salt, hsh, iters = hash_password("known-password")
    save_users(
        root / "users.json",
        {"known": UserRecord(username="known", salt_b64=salt, hash_b64=hsh, iterations=iters)},
    )
    app = create_app(
        server_root=str(root), users_db="users.json",
        worker_self_register=True, worker_self_register_max_accounts=100,
    )
    return TestClient(app, client=("203.0.113.7", 5555), raise_server_exceptions=False)


def _report(client, user: str):
    return client.post(
        "/v1/report_bad_shard",
        json={"sha256": "0" * 64, "reason": "probe"},
        auth=(user, _PASSWORD),
        headers=_HEADERS,
    )


_BAD_NAMES = [
    "two\nlines",                    # forges a second log line
    "tab\tname",
    "nul\x00byte",                   # Path() raises ValueError -> 500
    "x" * 300,                       # ENAMETOOLONG on the per-user bucket
    ".",
    "..",
    "-leading-dash",
    "slash/name",
    "back\\slash",
    "space name",
    "café",                     # non-ASCII: homoglyphs of real names
    "",
]


@pytest.mark.parametrize("name", _BAD_NAMES, ids=[repr(n)[:24] for n in _BAD_NAMES])
def test_a_bad_username_is_refused_and_creates_no_account(tmp_path: Path, name: str) -> None:
    client = _client(tmp_path)
    r = _report(client, name)
    # 400 for a refused name; an empty name never reaches registration (the
    # Basic-auth parser refuses it first), which is also a refusal.
    assert r.status_code in (400, 401), (r.status_code, r.text)
    assert set(load_users(tmp_path / "users.json")) == {"known"}


def test_a_refused_name_is_not_charged_as_a_failed_signin(tmp_path: Path) -> None:
    """Like a weak password: the credential is unacceptable, not wrong."""
    from chess_anti_engine.server.access import DEFAULT_FAILED_AUTH_MAX_PER_WINDOW as LIMIT

    client = _client(tmp_path)
    for _ in range(LIMIT + 2):
        assert _report(client, "bad name").status_code == 400
    assert _report(client, "good-name").status_code == 200


@pytest.mark.parametrize("name", ["w", "worker-01", "Box_2.gpu0", "a" * MAX_USERNAME_LENGTH])
def test_ordinary_names_still_register(tmp_path: Path, name: str) -> None:
    client = _client(tmp_path)
    assert _report(client, name).status_code == 200
    assert name in load_users(tmp_path / "users.json")


def test_an_existing_account_with_an_unusual_name_still_signs_in(tmp_path: Path) -> None:
    """The policy applies to NEW names only; operator-made accounts keep working."""
    client = _client(tmp_path)
    users = load_users(tmp_path / "users.json")
    salt, hsh, iters = hash_password(_PASSWORD)
    users["legacy name"] = UserRecord(
        username="legacy name", salt_b64=salt, hash_b64=hsh, iterations=iters,
    )
    save_users(tmp_path / "users.json", users)
    assert _report(client, "legacy name").status_code == 200


def test_the_policy_function_rejects_and_accepts() -> None:
    check_new_username("worker-01")
    with pytest.raises(InvalidUsername):
        check_new_username("a" * (MAX_USERNAME_LENGTH + 1))
