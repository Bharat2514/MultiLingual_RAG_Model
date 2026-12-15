"""Accounts: sign-up, login, logout, and isolation *between users*.

`test_documents_api.py` covers isolation between workspaces; these cover the
layer above it — a workspace id is only usable by the account that owns it.
"""

from __future__ import annotations

import pytest

from app.core.config import settings
from app.core.security import create_access_token
from app.db.models import AnswerSnapshot, Session
from tests.conftest import TEST_PASSWORD, signup

pytestmark = pytest.mark.asyncio

PDF_BYTES = b"%PDF-1.7\n" + b"0" * 500
AUTH = "/api/v1/auth"


@pytest.fixture(autouse=True)
def _no_real_ingestion(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "app.api.v1.documents._dispatch_ingestion", lambda doc_id, background: "test"
    )
    monkeypatch.setattr("app.core.config.settings.storage.local_dir", tmp_path)


def _upload(client, session_id: str | None = None):
    return client.post(
        "/api/v1/documents",
        files={"files": ("report.pdf", PDF_BYTES, "application/pdf")},
        headers={"X-Session-ID": session_id} if session_id else {},
    )


class TestSignup:
    async def test_creates_account_logs_in_and_gives_a_workspace(self, anon_client):
        response = await anon_client.post(
            f"{AUTH}/signup",
            json={
                "email": "  Asha@Example.COM ",
                "password": TEST_PASSWORD,
                "display_name": "Asha",
            },
        )

        assert response.status_code == 201
        body = response.json()
        assert body["user"]["email"] == "asha@example.com"
        assert body["user"]["display_name"] == "Asha"
        assert len(body["workspaces"]) == 1

        cookie = response.headers["set-cookie"].lower()
        assert settings.auth.cookie_name in cookie
        assert "httponly" in cookie
        assert "samesite=lax" in cookie
        assert "password" not in response.text.lower().replace("password_min", "")

        me = await anon_client.get(f"{AUTH}/me")
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "asha@example.com"

    async def test_duplicate_email_is_rejected_case_insensitively(self, anon_client):
        await signup(anon_client, "dup@example.com")
        response = await anon_client.post(
            f"{AUTH}/signup", json={"email": "DUP@example.com", "password": TEST_PASSWORD}
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "EMAIL_TAKEN"

    @pytest.mark.parametrize(
        "payload",
        [
            {"email": "not-an-email", "password": TEST_PASSWORD},
            {"email": "short@example.com", "password": "1234567"},
            {"email": "spaces@example.com", "password": "         "},
        ],
    )
    async def test_rejects_invalid_input(self, anon_client, payload):
        response = await anon_client.post(f"{AUTH}/signup", json=payload)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"

    async def test_password_is_stored_hashed(self, anon_client, db_session):
        from app.db.models import UserCredential

        await signup(anon_client, "hash@example.com")
        credential = (await db_session.execute(UserCredential.__table__.select())).first()
        assert credential is not None
        assert TEST_PASSWORD not in credential.password_hash
        assert credential.password_hash.startswith("$argon2id$")


class TestLogin:
    async def test_login_with_right_password(self, anon_client, app):
        await signup(anon_client, "login@example.com")
        await anon_client.post(f"{AUTH}/logout")
        assert (await anon_client.get(f"{AUTH}/me")).status_code == 401

        response = await anon_client.post(
            f"{AUTH}/login", json={"email": "LOGIN@example.com", "password": TEST_PASSWORD}
        )
        assert response.status_code == 200
        assert (await anon_client.get(f"{AUTH}/me")).status_code == 200

    async def test_wrong_password_and_unknown_email_look_the_same(self, anon_client):
        await signup(anon_client, "same@example.com")
        await anon_client.post(f"{AUTH}/logout")

        wrong = await anon_client.post(
            f"{AUTH}/login", json={"email": "same@example.com", "password": "wrong password"}
        )
        unknown = await anon_client.post(
            f"{AUTH}/login", json={"email": "nobody@example.com", "password": "wrong password"}
        )

        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json()["error"] == unknown.json()["error"]
        assert wrong.json()["error"]["code"] == "INVALID_CREDENTIALS"

    async def test_repeated_failures_are_rate_limited(self, anon_client, monkeypatch):
        monkeypatch.setattr(settings.auth, "max_failed_logins", 3)
        await signup(anon_client, "brute@example.com")
        bad = {"email": "brute@example.com", "password": "guess guess"}

        for _ in range(3):
            assert (await anon_client.post(f"{AUTH}/login", json=bad)).status_code == 401
        blocked = await anon_client.post(
            f"{AUTH}/login", json={"email": "brute@example.com", "password": TEST_PASSWORD}
        )
        assert blocked.status_code == 429

    async def test_logout_clears_the_cookie(self, client):
        response = await client.post(f"{AUTH}/logout")
        assert response.status_code == 204
        assert (await client.get("/api/v1/documents")).status_code == 401


class TestTokens:
    async def test_document_endpoints_require_login(self, anon_client):
        for method, path in [
            ("GET", "/api/v1/documents"),
            ("POST", "/api/v1/search"),
            ("POST", "/api/v1/chat"),
        ]:
            response = await anon_client.request(method, path, json={"query": "x"})
            assert response.status_code == 401, path
            assert response.json()["error"]["code"] == "UNAUTHORIZED"

    async def test_forged_or_tampered_token_is_rejected(self, anon_client):
        me = await signup(anon_client, "real@example.com")
        anon_client.cookies.clear()

        token, _ = create_access_token(me["user"]["user_id"])
        tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
        response = await anon_client.get(
            f"{AUTH}/me", headers={"Authorization": f"Bearer {tampered}"}
        )
        assert response.status_code == 401

    async def test_bearer_token_works_for_api_clients(self, anon_client):
        me = await signup(anon_client, "bearer@example.com")
        anon_client.cookies.clear()
        token, _ = create_access_token(me["user"]["user_id"])

        response = await anon_client.get(f"{AUTH}/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200

    async def test_token_signed_with_another_secret_is_rejected(self, anon_client, monkeypatch):
        me = await signup(anon_client, "secret@example.com")
        anon_client.cookies.clear()
        monkeypatch.setattr(settings.app, "session_secret", "some-other-secret-value-xxxxxxxxxxxxx")
        token, _ = create_access_token(me["user"]["user_id"])
        monkeypatch.undo()

        response = await anon_client.get(f"{AUTH}/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401


class TestUserIsolation:
    async def test_users_do_not_see_each_others_documents(self, make_client):
        alice = await make_client("alice@example.com")
        bob = await make_client("bob@example.com")

        assert (await _upload(alice)).status_code == 202

        assert (await alice.get("/api/v1/documents")).json()["total"] == 1
        assert (await bob.get("/api/v1/documents")).json()["total"] == 0

    async def test_cannot_use_another_users_workspace_id(self, make_client):
        alice = await make_client("alice2@example.com")
        bob = await make_client("bob2@example.com")
        alice_ws = (await alice.get(f"{AUTH}/me")).json()["workspaces"][0]["session_id"]
        doc_id = (await _upload(alice, alice_ws)).json()["accepted"][0]["doc_id"]

        # Bob learns Alice's workspace id and sends it as the header.
        for method, path in [
            ("GET", "/api/v1/documents"),
            ("GET", f"/api/v1/documents/{doc_id}"),
            ("DELETE", f"/api/v1/documents/{doc_id}"),
        ]:
            response = await bob.request(method, path, headers={"X-Session-ID": alice_ws})
            assert response.status_code == 403, path

        assert (await _upload(bob, alice_ws)).status_code == 403
        assert (
            await alice.get(f"/api/v1/documents/{doc_id}", headers={"X-Session-ID": alice_ws})
        ).status_code == 200

    async def test_same_user_sees_their_documents_on_a_new_device(self, make_client, app):
        import httpx

        first = await make_client("device@example.com")
        await _upload(first)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as second:
            login = await second.post(
                f"{AUTH}/login", json={"email": "device@example.com", "password": TEST_PASSWORD}
            )
            assert login.status_code == 200
            assert (await second.get("/api/v1/documents")).json()["total"] == 1

    async def test_rejects_workspace_ids_that_could_walk_a_path(self, client):
        response = await client.get("/api/v1/documents", headers={"X-Session-ID": "../../etc"})
        assert response.status_code == 422


class TestWorkspaces:
    async def test_create_and_list_workspaces(self, client):
        created = await client.post(f"{AUTH}/workspaces", json={"label": "Tax papers"})
        assert created.status_code == 201
        new_id = created.json()["session_id"]

        await _upload(client, new_id)
        workspaces = (await client.get(f"{AUTH}/me")).json()["workspaces"]

        assert len(workspaces) == 2
        by_id = {w["session_id"]: w for w in workspaces}
        assert by_id[new_id]["label"] == "Tax papers"
        assert by_id[new_id]["document_count"] == 1

    async def test_anonymous_pre_signup_workspace_is_claimed(self, client, db_session):
        # A workspace from before accounts existed: no owner yet.
        db_session.add(Session(session_id="sess_legacy_browser_key"))
        await db_session.flush()

        response = await client.get(
            "/api/v1/documents", headers={"X-Session-ID": "sess_legacy_browser_key"}
        )
        assert response.status_code == 200
        ids = [w["session_id"] for w in (await client.get(f"{AUTH}/me")).json()["workspaces"]]
        assert "sess_legacy_browser_key" in ids


class TestClaim:
    async def test_claims_an_unowned_workspace(self, client, db_session):
        db_session.add(Session(session_id="sess_old_browser"))
        await db_session.flush()

        response = await client.post(
            f"{AUTH}/workspaces/claim", json={"session_id": "sess_old_browser"}
        )
        assert response.status_code == 200
        assert response.json()["session_id"] == "sess_old_browser"

    async def test_unknown_or_foreign_workspace_cannot_be_claimed(self, make_client):
        alice = await make_client("claim-a@example.com")
        bob = await make_client("claim-b@example.com")
        alice_ws = (await alice.get(f"{AUTH}/me")).json()["workspaces"][0]["session_id"]

        for ws in ("sess_never_existed", alice_ws):
            response = await bob.post(f"{AUTH}/workspaces/claim", json={"session_id": ws})
            assert response.status_code == 404
        # ...and the unknown one was not created as a side effect.
        assert len((await bob.get(f"{AUTH}/me")).json()["workspaces"]) == 1


class TestSharedAnswers:
    async def _snapshot(self, db_session, session_id: str, shared: bool) -> str:
        snapshot = AnswerSnapshot(
            request_id="req_1",
            session_id=session_id,
            query="q",
            answer="a",
            language="en",
            citations=[],
            evidence_hash="0" * 64,
            shared=shared,
        )
        db_session.add(snapshot)
        await db_session.flush()
        return snapshot.answer_id

    async def test_shared_answer_opens_without_login(self, anon_client, db_session):
        answer_id = await self._snapshot(db_session, "sess_someone", shared=True)
        assert (await anon_client.get(f"/api/v1/answers/{answer_id}")).status_code == 200

    async def test_unshared_answer_is_private_to_its_owner(self, make_client, db_session):
        alice = await make_client("owner@example.com")
        bob = await make_client("other@example.com")
        alice_ws = (await alice.get(f"{AUTH}/me")).json()["workspaces"][0]["session_id"]
        answer_id = await self._snapshot(db_session, alice_ws, shared=False)

        # The owner can read it from any workspace, without naming one.
        assert (await alice.get(f"/api/v1/answers/{answer_id}")).status_code == 200
        # Knowing the workspace id is no longer enough without its account.
        headers = {"X-Session-ID": alice_ws}
        assert (await bob.get(f"/api/v1/answers/{answer_id}", headers=headers)).status_code == 404


@pytest.mark.parametrize("secret", ["dev-only-insecure-secret", "too-short"])
async def test_production_refuses_a_weak_secret(monkeypatch, secret):
    from app.main import _check_auth_secret

    monkeypatch.setattr(settings.app, "env", "production")
    monkeypatch.setattr(settings.app, "session_secret", secret)
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        _check_auth_secret()

    monkeypatch.setattr(settings.app, "session_secret", "x" * 48)
    _check_auth_secret()
