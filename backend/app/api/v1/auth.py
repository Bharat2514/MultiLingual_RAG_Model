"""Sign-up, login, logout, and the signed-in user's workspaces."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.config import settings
from app.core.context import get_request_id
from app.core.errors import InvalidCredentialsError, NotFoundError, RateLimitedError
from app.core.logging import get_logger
from app.core.security import create_access_token, login_limiter
from app.db.models import User
from app.db.session import get_db
from app.schemas.auth import (
    LoginRequest,
    MeResponse,
    SignupRequest,
    UserOut,
    Workspace,
    WorkspaceClaim,
    WorkspaceCreate,
)
from app.services import auth as auth_service

router = APIRouter(prefix="/auth", tags=["auth"])
log = get_logger(__name__)


def _cookie_secure() -> bool:
    configured = settings.auth.cookie_secure
    return settings.app.is_production if configured is None else configured


def _set_login_cookie(response: Response, user: User) -> None:
    token, ttl = create_access_token(user.user_id)
    response.set_cookie(
        key=settings.auth.cookie_name,
        value=token,
        max_age=ttl,
        httponly=True,
        secure=_cookie_secure(),
        samesite=settings.auth.cookie_samesite,
        domain=settings.auth.cookie_domain,
        path="/",
    )


async def _me(db: AsyncSession, user: User) -> MeResponse:
    return MeResponse(
        request_id=get_request_id(),
        user=UserOut(user_id=user.user_id, email=user.email or "", display_name=user.display_name),
        workspaces=await auth_service.list_workspaces(db, user),
    )


@router.post(
    "/signup",
    response_model=MeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an account and log in",
)
async def signup(
    body: SignupRequest, response: Response, db: AsyncSession = Depends(get_db)
) -> MeResponse:
    user = await auth_service.create_user(
        db, email=body.email, password=body.password, display_name=body.display_name
    )
    _set_login_cookie(response, user)
    log.info("user_signed_up", user_id=user.user_id)
    return await _me(db, user)


@router.post("/login", response_model=MeResponse, summary="Log in with email and password")
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> MeResponse:
    client_ip = request.client.host if request.client else "unknown"
    key = f"{body.email}|{client_ip}"
    if login_limiter.is_blocked(key):
        raise RateLimitedError("Too many failed login attempts. Try again in a few minutes.")
    try:
        user = await auth_service.authenticate(db, email=body.email, password=body.password)
    except InvalidCredentialsError:
        login_limiter.record_failure(key)
        raise
    login_limiter.reset(key)
    _set_login_cookie(response, user)
    log.info("user_logged_in", user_id=user.user_id)
    return await _me(db, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Log out")
async def logout(response: Response) -> Response:
    response.delete_cookie(
        key=settings.auth.cookie_name,
        path="/",
        domain=settings.auth.cookie_domain,
        secure=_cookie_secure(),
        httponly=True,
        samesite=settings.auth.cookie_samesite,
    )
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.get("/me", response_model=MeResponse, summary="The logged-in user and their workspaces")
async def me(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> MeResponse:
    return await _me(db, user)


@router.post(
    "/workspaces",
    response_model=Workspace,
    status_code=status.HTTP_201_CREATED,
    summary="Create an empty workspace",
)
async def create_workspace(
    body: WorkspaceCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Workspace:
    workspace = await auth_service.create_workspace(db, user, body.label)
    return Workspace(
        session_id=workspace.session_id,
        label=workspace.label,
        document_count=0,
        last_seen_at=workspace.last_seen_at,
    )


@router.post(
    "/workspaces/claim",
    response_model=Workspace,
    summary="Adopt a workspace created before accounts existed",
)
async def claim_workspace(
    body: WorkspaceClaim,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Workspace:
    """Documents uploaded anonymously live in a workspace keyed by the browser.
    The first account to claim that key gets them. Unknown keys and keys owned
    by another account answer 404 alike."""
    workspace = await auth_service.claim_workspace(db, user, body.session_id)
    if workspace is None:
        raise NotFoundError("No unclaimed workspace with that id.")
    workspaces = {w.session_id: w for w in await auth_service.list_workspaces(db, user)}
    return workspaces[workspace.session_id]
