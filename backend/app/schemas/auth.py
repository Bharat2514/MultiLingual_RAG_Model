"""Sign-up, login, and the signed-in user's profile."""

from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.core.config import settings

# Deliberately loose: one "@", something on each side, a dot in the domain.
# Real validation is "can the user log in with it", not RFC 5322.
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalise_email(value: str) -> str:
    value = value.strip().lower()
    if len(value) > 320 or not _EMAIL.match(value):
        raise ValueError("Enter a valid email address.")
    return value


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(min_length=1, max_length=256)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        return _normalise_email(v)


class SignupRequest(LoginRequest):
    display_name: str | None = Field(default=None, max_length=255)

    @field_validator("password")
    @classmethod
    def _password(cls, v: str) -> str:
        if len(v) < settings.auth.password_min_length:
            raise ValueError(
                f"Password must be at least {settings.auth.password_min_length} characters."
            )
        if v.strip() == "":
            raise ValueError("Password cannot be only spaces.")
        return v

    @field_validator("display_name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        v = (v or "").strip()
        return v or None


class Workspace(BaseModel):
    session_id: str
    label: str | None = None
    document_count: int = 0
    last_seen_at: datetime | None = None


class UserOut(BaseModel):
    user_id: str
    email: str
    display_name: str | None = None


class MeResponse(BaseModel):
    request_id: str
    user: UserOut
    #: Most recently used first; the first one is the default workspace.
    workspaces: list[Workspace]


class WorkspaceClaim(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)


class WorkspaceCreate(BaseModel):
    label: str | None = Field(default=None, max_length=255)
