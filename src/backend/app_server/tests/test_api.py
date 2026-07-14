"""Integration tests — each test uses its own event loop and DB engine."""
import asyncio

import pytest
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from src.main import app
from src.core.security import create_access_token
from src.dependencies import get_db
from src.config import settings

TEST_USER = "sys-admin-00000000-0000-0000-0000-00"


def _headers():
    return {"Authorization": f"Bearer {create_access_token(TEST_USER, 'admin')}"}


async def _run_test(coro):
    """Run an async test with a fresh DB engine bound to its own loop."""
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _get_test_db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = _get_test_db
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            await coro(c)
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


def run(coro):
    return asyncio.run(_run_test(coro))


# ── Auth ──

class TestAuth:
    def test_register(self):
        async def t(c):
            r = await c.post("/api/v1/auth/register", json={
                "username": "pytest_user", "password": "Test1234!",
                "display_name": "Pytest", "role": "operator",
            })
            assert r.status_code in (200, 400)
        run(t)

    def test_login_bad_password(self):
        async def t(c):
            r = await c.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong"})
            assert r.status_code == 401
        run(t)

    def test_me_unauthorized(self):
        async def t(c):
            r = await c.get("/api/v1/auth/me")
            assert r.status_code == 401
        run(t)

    def test_me_with_token(self):
        async def t(c):
            r = await c.get("/api/v1/auth/me", headers=_headers())
            assert r.status_code in (200, 404)
        run(t)


# ── Dogs ──

class TestDogs:
    def test_list_dogs(self):
        async def t(c):
            r = await c.get("/api/v1/dogs", headers=_headers())
            assert r.status_code == 200
            assert isinstance(r.json(), list)
        run(t)

    def test_create_and_delete(self):
        async def t(c):
            r = await c.post("/api/v1/dogs", headers=_headers(), json={
                "name": "pytest-dog", "serial_number": "PYTEST", "ip_address": "10.0.0.99",
            })
            assert r.status_code == 201
            did = r.json()["id"]
            r = await c.delete(f"/api/v1/dogs/{did}", headers=_headers())
            assert r.status_code == 204
        run(t)

    def test_unauthorized(self):
        async def t(c):
            r = await c.get("/api/v1/dogs")
            assert r.status_code == 401
        run(t)


# ── Patrols ──

class TestPatrols:
    def test_list(self):
        async def t(c):
            r = await c.get("/api/v1/patrols", headers=_headers())
            assert r.status_code == 200
        run(t)

    def test_create_and_delete(self):
        async def t(c):
            r = await c.post("/api/v1/patrols", headers=_headers(), json={
                "task_name": "pytest-patrol",
                "waypoints": [
                    {"sequence_order": 1, "latitude": 28.25, "longitude": 112.97, "action_type": "PASS"},
                    {"sequence_order": 2, "latitude": 28.251, "longitude": 112.971, "action_type": "SCAN"},
                ],
            })
            assert r.status_code == 201
            assert len(r.json().get("waypoints", [])) == 2
            await c.delete(f"/api/v1/patrols/{r.json()['task_id']}", headers=_headers())
        run(t)

    def test_update(self):
        async def t(c):
            r = await c.post("/api/v1/patrols", headers=_headers(), json={
                "task_name": "pytest-upd", "waypoints": [
                    {"sequence_order": 1, "latitude": 28.25, "longitude": 112.97, "action_type": "PASS"},
                ],
            })
            tid = r.json()["task_id"]
            r = await c.put(f"/api/v1/patrols/{tid}", headers=_headers(), json={"task_name": "updated"})
            assert r.status_code == 200
            assert r.json()["task_name"] == "updated"
            await c.delete(f"/api/v1/patrols/{tid}", headers=_headers())
        run(t)

    def test_deploy_not_found(self):
        async def t(c):
            r = await c.post("/api/v1/patrols/no-such-id/deploy", headers=_headers())
            assert r.status_code == 404
        run(t)


# ── Threats ──

class TestThreats:
    def test_list_alerts(self):
        async def t(c):
            r = await c.get("/api/v1/threats/alerts", headers=_headers())
            assert r.status_code == 200
        run(t)

    def test_alert_stats(self):
        async def t(c):
            r = await c.get("/api/v1/threats/alerts/stats", headers=_headers())
            assert r.status_code == 200
            assert "total" in r.json()
        run(t)

    def test_create_alert(self):
        async def t(c):
            r = await c.post("/api/v1/threats/alerts", headers=_headers(), json={
                "alert_level": "HIGH", "message": "pytest alert",
            })
            assert r.status_code == 201
            assert r.json()["alert_level"] == "HIGH"
        run(t)

    def test_alert_action_not_found(self):
        async def t(c):
            r = await c.post("/api/v1/threats/alerts/nonexistent/action",
                headers=_headers(), json={"action": "acknowledge"})
            assert r.status_code == 404
        run(t)

    def test_archive(self):
        async def t(c):
            r = await c.get("/api/v1/threats/archive", headers=_headers())
            assert r.status_code == 200
        run(t)

    def test_marks_crud(self):
        async def t(c):
            r = await c.post("/api/v1/threats/marks", headers=_headers(), json={
                "mark_type": "CAUTION", "latitude": 28.251, "longitude": 112.971,
                "radius_meters": 15, "notes": "pytest",
            })
            assert r.status_code == 201
            mid = r.json()["mark_id"]
            r = await c.put(f"/api/v1/threats/marks/{mid}", headers=_headers(), json={"notes": "upd"})
            assert r.status_code == 200
            r = await c.delete(f"/api/v1/threats/marks/{mid}", headers=_headers())
            assert r.status_code == 204
        run(t)

    def test_rules_crud(self):
        async def t(c):
            r = await c.post("/api/v1/threats/rules", headers=_headers(), json={
                "rule_name": "pytest rule", "rule_type": "classification",
                "rule_condition": {"class_label": "pytest"},
                "rule_action": {"threat_type": "INTRUSION"},
            })
            assert r.status_code == 201
            rid = r.json()["rule_id"]
            r = await c.put(f"/api/v1/threats/rules/{rid}", headers=_headers(), json={"is_active": False})
            assert r.status_code == 200
            r = await c.delete(f"/api/v1/threats/rules/{rid}", headers=_headers())
            assert r.status_code == 204
        run(t)
