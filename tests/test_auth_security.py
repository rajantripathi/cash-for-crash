"""Regression tests for authentication bootstrap and role assignment."""

import pytest

from backend.api import auth as auth_module
from backend.api.auth import InMemoryUserStore, UserCreate, UserRole
from backend.api.routes import auth as auth_routes


def _user_payload(username: str, role: UserRole) -> UserCreate:
    return UserCreate(
        email=f"{username}@example.com",
        username=username,
        full_name=username.title(),
        password="StrongPass123!",
        role=role,
    )


def test_startup_requires_an_initial_admin(monkeypatch):
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    store = InMemoryUserStore()

    with pytest.raises(RuntimeError, match="BOOTSTRAP_ADMIN_PASSWORD"):
        auth_module.require_initial_admin(store)


def test_bootstrap_password_creates_an_active_admin(monkeypatch):
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "BootstrapPass123!")
    store = InMemoryUserStore()

    auth_module.require_initial_admin(store)
    assert store.get_user("admin").role == UserRole.ADMIN


@pytest.mark.asyncio
async def test_admin_can_assign_role_when_creating_user(monkeypatch):
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "BootstrapPass123!")
    store = InMemoryUserStore()
    monkeypatch.setattr(auth_routes, "user_store", store)

    created = await auth_routes.create_user(
        _user_payload("investigator", UserRole.INVESTIGATOR),
        current_user=store.get_user("admin"),
    )

    assert created.role == UserRole.INVESTIGATOR


@pytest.mark.asyncio
async def test_public_registration_cannot_self_assign_admin(monkeypatch):
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    store = InMemoryUserStore()
    monkeypatch.setattr(auth_routes, "user_store", store)

    created = await auth_routes.register(
        _user_payload("untrusted", UserRole.ADMIN)
    )

    assert created.role == UserRole.VIEWER
