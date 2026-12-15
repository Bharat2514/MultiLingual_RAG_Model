"""Shared FastAPI dependencies: who is calling, and which workspace they act in."""

from __future__ import annotations

import re

from fastapi import Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import UnauthorizedError, ValidationError
from app.core.security import decode_access_token
from app.db.models import User
from app.db.session import get_db
from app.services import auth as auth_service

SESSION_ID_HEADER = "X-Session-ID"

# Workspace ids double as storage-path prefixes (`{session_id}/{doc_id}.pdf`),
# so anything that could walk a path is refused outright.
_WORKSPACE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _token(request: Request) -> str | None:
    """The login token: the httpOnly cookie, or a Bearer header for API clients."""
    cookie = request.cookies.get(settings.auth.cookie_name)
    if cookie:
        return cookie
    header = request.headers.get("Authorization", "")
    scheme, _, value = header.partition(" ")
    return value.strip() if scheme.lower() == "bearer" and value.strip() else None


async def get_optional_user(request: Request, db: AsyncSession = Depends(get_db)) -> User | None:
    token = _token(request)
    user_id = decode_access_token(token) if token else None
    if user_id is None:
        return None
    user = await db.get(User, user_id)
    if user is not None:
        request.state.user_id = user.user_id
    return user


async def get_current_user(user: User | None = Depends(get_optional_user)) -> User:
    if user is None:
        raise UnauthorizedError("Please log in to continue.")
    return user


def _requested_workspace(x_session_id: str | None) -> str | None:
    value = (x_session_id or "").strip()
    if not value:
        return None
    if not _WORKSPACE_ID.match(value):
        raise ValidationError("Invalid workspace id.", details={"header": SESSION_ID_HEADER})
    return value


async def get_session_id(
    request: Request,
    user: User = Depends(get_current_user),
    x_session_id: str | None = Header(default=None, alias=SESSION_ID_HEADER),
    db: AsyncSession = Depends(get_db),
) -> str:
    """Resolve the caller's document scope (FR-19).

    Every document query filters on the value returned here, so it is the
    isolation boundary. The client may *choose* a workspace with the
    `X-Session-ID` header, but the server decides whether it may use it: the
    workspace must belong to the logged-in user (see
    `auth_service.resolve_workspace`). Without the header the user's most
    recently used workspace is used.
    """
    session_id = await auth_service.resolve_workspace(db, user, _requested_workspace(x_session_id))
    request.state.session_id = session_id
    return session_id
