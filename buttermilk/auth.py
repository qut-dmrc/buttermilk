# SPDX-License-Identifier: GPL-3.0-or-later
"""Logins that expire during a run: a Google application-default login, renewed by google-auth as needed.

The token is added under the retry layer (see wrapper._AuthTransport), so every try, including one sent after a long
Retry-After, carries a token that is valid when it is sent. Tokens are never saved or logged.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import anyio
import httpx

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_RENEW_HINT = (
    "Run `gcloud auth application-default login`, then run the same command again: finished observations are saved and the run resumes from there."
)


class LoginExpiredError(RuntimeError):
    """The login cannot be renewed (revoked or expired), or the platform still refuses it after a renewal. Stops the run."""


class RenewalUnreachable(httpx.ConnectError):
    """The token server could not be reached or answered with a transient error: retried like any network error."""


class GoogleAuth(httpx.Auth):
    """Bearer token from Google application-default credentials, renewed by google-auth before it expires.

    One instance is shared by every call of a run, so concurrent calls share one renewal. A 401 triggers one renewal and
    one retry; a second 401, or a renewal that fails, raises LoginExpiredError. Needs the [google] extra.
    """

    def __init__(self, credentials: Any = None, *, scopes: tuple[str, ...] = (CLOUD_PLATFORM_SCOPE,)) -> None:
        self._credentials = credentials
        self._scopes = scopes
        self._lock = anyio.Lock()
        self._issued: dict[str, None] = {}  # every token, in order of use, this login has used, redacted wherever buttermilk redacts secrets

    def secrets(self) -> dict[str, str]:
        """The tokens this login has used, keyed by a printable label, for redaction."""
        return {f"[google_access_token_{n}]": token for n, token in enumerate(self._issued)}

    def _load(self) -> tuple[Any, Any, Any]:
        try:
            import google.auth  # noqa: PLC0415 - optional extra, needed only by endpoints with auth: google
            import google.auth.exceptions  # noqa: PLC0415
            from google.auth.transport.requests import Request  # noqa: PLC0415 - renewal needs `requests` too
        except ImportError as exc:
            msg = f"auth: google needs the [google] extra (google-auth with requests): pip install 'buttermilk[google]' ({exc})"
            raise ImportError(msg) from exc
        if self._credentials is None:
            try:
                self._credentials, _ = google.auth.default(scopes=list(self._scopes))
            except google.auth.exceptions.DefaultCredentialsError as exc:
                msg = f"No Google application-default login was found ({exc}). {_RENEW_HINT}"
                raise LoginExpiredError(msg) from exc
        return self._credentials, Request, google.auth.exceptions

    async def token(self, *, rejected: str | None = None) -> str:
        """A valid token: renewed if it has expired (or is about to), or if it is `rejected`, the one a 401 refused.

        Raises LoginExpiredError if renewal is refused, and RenewalUnreachable (an httpx.ConnectError, so retried) if
        the token server cannot be reached.
        """
        async with self._lock:  # one renewal at a time; calls waiting here then reuse the renewed token
            # google.auth.default() may probe the metadata server, so it runs in a worker thread, as renewal does.
            credentials, request, errors = await anyio.to_thread.run_sync(self._load) if self._credentials is None else self._load()
            if not credentials.valid or credentials.token == rejected:
                try:
                    await anyio.to_thread.run_sync(credentials.refresh, request())
                except (errors.TransportError, errors.TimeoutError) as exc:
                    msg = f"Renewing the Google login failed: {type(exc).__name__}: {exc}"
                    raise RenewalUnreachable(msg) from exc
                except errors.RefreshError as exc:
                    if exc.retryable:  # google-auth's own "try again", e.g. a 5xx from the token server
                        msg = f"Renewing the Google login failed: {exc}"
                        raise RenewalUnreachable(msg) from exc
                    msg = f"The Google login could not be renewed ({exc}). {_RENEW_HINT}"
                    raise LoginExpiredError(msg) from exc
            self._issued.setdefault(str(credentials.token))
            return str(credentials.token)

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        token = await self.token()
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code != 401:
            return
        request.headers["Authorization"] = f"Bearer {await self.token(rejected=token)}"
        response = yield request
        if response.status_code == 401:
            msg = f"The platform refused the Google login (401) even after renewing it. {_RENEW_HINT}"
            raise LoginExpiredError(msg)


def resolve_auth(auth: str | httpx.Auth | None) -> httpx.Auth | None:
    """An endpoint's `auth` setting as an httpx.Auth: "google" (application-default login), your own httpx.Auth, or None."""
    if auth is None or isinstance(auth, httpx.Auth):
        return auth
    if auth == "google":
        return GoogleAuth()
    msg = f"auth must be 'google' or an httpx.Auth object, not {auth!r}"
    raise ValueError(msg)


def auth_method(auth: httpx.Auth | None) -> str | None:
    """What the manifest records: the method, never a token."""
    if auth is None:
        return None
    return "google" if isinstance(auth, GoogleAuth) else f"custom:{type(auth).__qualname__}"
