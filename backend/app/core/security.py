"""Password hashing, login tokens, and the failed-login limiter.

Passwords are hashed with argon2id. Hashing is deliberately slow (tens of
milliseconds of CPU), so the async callers run it in a worker thread — on the
event loop it would stall every other user's request while it ran.

Login tokens are short-lived HS256 JWTs carrying only the user id. They are
signed with ``APP__SESSION_SECRET``; rotating that secret logs everyone out.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import settings

_hasher = PasswordHasher()
_ALGORITHM = "HS256"
_ISSUER = "polydoc"

# Verified against when the email is unknown, so a login for a missing account
# costs the same time as one with a wrong password and the response time does
# not reveal which emails are registered.
_DUMMY_HASH = _hasher.hash("polydoc-timing-equaliser")


async def hash_password(password: str) -> str:
    return await asyncio.to_thread(_hasher.hash, password)


async def verify_password(password: str, password_hash: str | None) -> bool:
    def _verify() -> bool:
        try:
            return _hasher.verify(password_hash or _DUMMY_HASH, password) and bool(password_hash)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    return await asyncio.to_thread(_verify)


def create_access_token(user_id: str) -> tuple[str, int]:
    """Return a signed token for `user_id` and its lifetime in seconds."""
    ttl = settings.auth.token_ttl_hours * 3600
    now = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "iss": _ISSUER,
        "iat": now,
        "exp": now + timedelta(seconds=ttl),
    }
    return jwt.encode(payload, settings.app.session_secret, algorithm=_ALGORITHM), ttl


def decode_access_token(token: str) -> str | None:
    """The user id in a valid token, or None for any invalid/expired one."""
    try:
        payload = jwt.decode(
            token,
            settings.app.session_secret,
            algorithms=[_ALGORITHM],
            issuer=_ISSUER,
            options={"require": ["sub", "exp", "iat"]},
        )
    except jwt.PyJWTError:
        return None
    sub = payload.get("sub")
    return sub if isinstance(sub, str) and sub else None


class FailedLoginLimiter:
    """Sliding-window count of failed logins per key (email + client IP).

    In-process only: with several API workers each keeps its own count, so the
    effective limit is per worker. That still turns online password guessing
    from thousands of tries a minute into a handful; move it to Redis if the
    API is scaled out behind a load balancer.
    """

    def __init__(self) -> None:
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _window(self, key: str, now: float) -> deque[float]:
        window = self._failures.setdefault(key, deque())
        horizon = now - settings.auth.failed_login_window_seconds
        while window and window[0] < horizon:
            window.popleft()
        return window

    def is_blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._window(key, time.monotonic())) >= settings.auth.max_failed_logins

    def record_failure(self, key: str) -> None:
        with self._lock:
            self._window(key, time.monotonic()).append(time.monotonic())

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._failures.clear()
            else:
                self._failures.pop(key, None)


login_limiter = FailedLoginLimiter()
