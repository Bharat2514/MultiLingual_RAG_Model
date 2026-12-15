"""Accounts and the workspaces each account owns.

A *workspace* is the existing `Session` row: the boundary every document,
chunk, vector and answer is already filtered on. Authentication only decides
*who may use which workspace* — nothing downstream of `get_session_id` had to
change for users to be isolated from each other.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import EmailTakenError, ForbiddenError, InvalidCredentialsError
from app.core.security import hash_password, verify_password
from app.db.models import Document, User, UserCredential
from app.db.models import Session as SessionModel
from app.schemas.auth import Workspace

# Touching `last_seen_at` on every request would turn every read into a write;
# once a minute is plenty to order workspaces by recent use.
_SEEN_RESOLUTION = timedelta(minutes=1)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def new_workspace_id() -> str:
    return f"sess_{uuid.uuid4().hex[:24]}"


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    return await db.scalar(select(User).where(User.email == email))


async def create_user(
    db: AsyncSession, *, email: str, password: str, display_name: str | None
) -> User:
    if await get_user_by_email(db, email) is not None:
        raise EmailTakenError()
    password_hash = await hash_password(password)
    user = User(email=email, display_name=display_name)
    db.add(user)
    try:
        await db.flush()
    except IntegrityError as exc:  # two sign-ups for one email raced each other
        raise EmailTakenError() from exc
    db.add(UserCredential(user_id=user.user_id, password_hash=password_hash))
    db.add(
        SessionModel(
            session_id=new_workspace_id(),
            user_id=user.user_id,
            label="My documents",
            last_seen_at=_utcnow(),
        )
    )
    await db.flush()
    return user


async def authenticate(db: AsyncSession, *, email: str, password: str) -> User:
    user = await get_user_by_email(db, email)
    credential = await db.get(UserCredential, user.user_id) if user else None
    # Always verify — against a dummy hash when there is no account — so the
    # response time does not reveal which emails are registered.
    ok = await verify_password(password, credential.password_hash if credential else None)
    if not ok or user is None or credential is None:
        raise InvalidCredentialsError()
    credential.last_login_at = _utcnow()
    return user


def _touch(workspace: SessionModel) -> None:
    now = _utcnow()
    seen = workspace.last_seen_at
    if seen is not None and seen.tzinfo is None:  # SQLite drops the tz
        seen = seen.replace(tzinfo=UTC)
    if seen is None or now - seen > _SEEN_RESOLUTION:
        workspace.last_seen_at = now


async def resolve_workspace(db: AsyncSession, user: User, requested: str | None) -> str:
    """The workspace this request acts in, checked against its owner.

    * no id requested → the user's most recently used workspace (created if
      the user somehow has none);
    * an id the user owns → that one;
    * an id nobody owns yet → created for this user. Before accounts existed
      workspaces were anonymous browser keys, so this is also how a user keeps
      the documents they uploaded before signing up;
    * an id another user owns → 403.
    """
    if not requested:
        workspace = await db.scalar(
            select(SessionModel)
            .where(SessionModel.user_id == user.user_id)
            .order_by(SessionModel.last_seen_at.desc().nulls_last(), SessionModel.created_at.desc())
            .limit(1)
        )
        if workspace is None:
            workspace = SessionModel(
                session_id=new_workspace_id(), user_id=user.user_id, label="My documents"
            )
            db.add(workspace)
        _touch(workspace)
        await db.flush()
        return workspace.session_id

    workspace = await db.get(SessionModel, requested)
    if workspace is None:
        workspace = SessionModel(session_id=requested, user_id=user.user_id)
        db.add(workspace)
    elif workspace.user_id is None:
        workspace.user_id = user.user_id
    elif workspace.user_id != user.user_id:
        raise ForbiddenError("This workspace belongs to another account.")
    _touch(workspace)
    await db.flush()
    return workspace.session_id


async def claim_workspace(db: AsyncSession, user: User, session_id: str) -> SessionModel | None:
    """Adopt an existing, unowned (pre-accounts) workspace. Never creates one."""
    workspace = await db.get(SessionModel, session_id)
    if workspace is None or workspace.user_id not in (None, user.user_id):
        return None
    workspace.user_id = user.user_id
    _touch(workspace)
    await db.flush()
    return workspace


async def owned_workspace(db: AsyncSession, user: User, session_id: str) -> SessionModel | None:
    workspace = await db.get(SessionModel, session_id)
    return workspace if workspace is not None and workspace.user_id == user.user_id else None


async def list_workspaces(db: AsyncSession, user: User) -> list[Workspace]:
    counts = (
        select(Document.session_id, func.count().label("n"))
        .group_by(Document.session_id)
        .subquery()
    )
    rows = await db.execute(
        select(SessionModel, func.coalesce(counts.c.n, 0))
        .outerjoin(counts, counts.c.session_id == SessionModel.session_id)
        .where(SessionModel.user_id == user.user_id)
        .order_by(SessionModel.last_seen_at.desc().nulls_last(), SessionModel.created_at.desc())
    )
    return [
        Workspace(
            session_id=workspace.session_id,
            label=workspace.label,
            document_count=count,
            last_seen_at=workspace.last_seen_at,
        )
        for workspace, count in rows.all()
    ]


async def create_workspace(db: AsyncSession, user: User, label: str | None) -> SessionModel:
    workspace = SessionModel(
        session_id=new_workspace_id(),
        user_id=user.user_id,
        label=(label or "").strip() or None,
        last_seen_at=_utcnow(),
    )
    db.add(workspace)
    await db.flush()
    return workspace
