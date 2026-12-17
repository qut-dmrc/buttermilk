# SPDX-License-Identifier: GPL-3.0-or-later
"""[google] extra: a Google login is renewed by google-auth for every try, under the retry layer, for a week-long run.

The token server is a real local HTTP server speaking Google's OAuth token protocol; google-auth and `requests` are the
real libraries. Only the clock of the retry waits is faked (buttermilk.wrapper._sleep), and an expired token is made
by moving its expiry into the past, as the passing of that time would.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest

pytest.importorskip("google.auth.transport.requests")

import google.oauth2.credentials
from google.oauth2.credentials import Credentials

import buttermilk
import buttermilk.wrapper
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Observation, ObservationSink, Record
from buttermilk.auth import GoogleAuth, LoginExpiredError
from tests.wire_server import Reply, WireRequest, WireServer, chat_completion, serve

pytestmark = [pytest.mark.extras, pytest.mark.anyio]

PARAMS = GenerationParams(temperature=0.0, max_tokens=8)


class TokenServer:
    """Google's token endpoint: issues tok-1, tok-2, ... or, once revoked, refuses with invalid_grant."""

    def __init__(self) -> None:
        self.issued = 0
        self.revoked = False
        self._lock = threading.Lock()

    def __call__(self, request: WireRequest) -> Reply:
        assert b"grant_type=refresh_token" in request.body
        if self.revoked:
            return Reply.json({"error": "invalid_grant", "error_description": "Token has been expired or revoked."}, status=400)
        with self._lock:
            self.issued += 1
            return Reply.json({"access_token": f"tok-{self.issued}", "expires_in": 3600, "token_type": "Bearer"})


@pytest.fixture
def tokens() -> Iterator[tuple[TokenServer, WireServer]]:
    issuer = TokenServer()
    with serve(issuer) as srv:
        yield issuer, srv


def _credentials(token_server: WireServer) -> Credentials:
    return Credentials(
        token=None, refresh_token="refresh-not-real", client_id="client", client_secret="secret", token_uri=f"{token_server.base_url}/token"
    )


def _expire(credentials: Credentials) -> None:
    credentials.expiry = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=1)  # google-auth keeps naive UTC


class Clock:
    """The retry waits, recorded instead of slept; `on_wait` runs as each wait "passes"."""

    def __init__(self) -> None:
        self.waits: list[float] = []
        self.on_wait: list[Callable[[], None]] = []

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        for hook in self.on_wait:
            hook()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(buttermilk.wrapper, "_sleep", fake.sleep)
    return fake


def _bearer(request: WireRequest) -> str | None:
    return next((value for key, value in request.headers.items() if key.lower() == "authorization"), None)


def _endpoint(base_url: str, auth: Any, **backoff: Any) -> LLMEndpoint:
    return LLMEndpoint(id="g", model="google/gemini-x", base_url=base_url, auth=auth, params=PARAMS, backoff=BackoffConfig(**backoff))


def _rows(tmp_path: Path) -> list[Observation]:
    return ObservationSink(tmp_path / "o.jsonl").read_observations_sync()


async def test_a_retry_after_a_long_wait_carries_a_renewed_token(tmp_path: Path, tokens: tuple[TokenServer, WireServer], clock: Clock) -> None:
    issuer, token_server = tokens
    credentials = _credentials(token_server)
    clock.on_wait.append(lambda: _expire(credentials))  # two hours pass: the first token has expired
    replies = [Reply.json({"error": {"message": "quota"}}, status=429, headers={"Retry-After": "7200"}), Reply.json(chat_completion("fine"))]
    with serve(lambda _: replies.pop(0)) as srv:
        await buttermilk.collect(
            records=[Record(record_id="r1", content="hi")], endpoints=[_endpoint(srv.base_url, GoogleAuth(credentials))], sink=tmp_path / "o.jsonl"
        )
    assert clock.waits == [7200.0]
    assert [_bearer(r) for r in srv.requests] == ["Bearer tok-1", "Bearer tok-2"]
    (obs,) = _rows(tmp_path)
    assert (obs.status, obs.attempt, issuer.issued) == ("ok", 2, 2)


async def test_an_unreachable_token_server_is_retried_like_a_network_error(
    tmp_path: Path, tokens: tuple[TokenServer, WireServer], clock: Clock
) -> None:
    issuer, token_server = tokens
    credentials = _credentials(token_server)
    down = {"for": 0}
    real = TokenServer.__call__

    def flaky(self: TokenServer, request: WireRequest) -> Reply:
        if down["for"]:
            down["for"] -= 1
            return Reply(mode="reset")
        return real(self, request)

    def outage() -> None:
        if len(clock.waits) == 1:
            _expire(credentials)
            down["for"] = 1

    clock.on_wait.append(outage)
    replies = [Reply.json({"error": {"message": "quota"}}, status=429, headers={"Retry-After": "60"}), Reply.json(chat_completion("fine"))]
    with pytest.MonkeyPatch.context() as mp, serve(lambda _: replies.pop(0)) as srv:
        mp.setattr(TokenServer, "__call__", flaky)
        await buttermilk.collect(
            records=[Record(record_id="r1", content="hi")], endpoints=[_endpoint(srv.base_url, GoogleAuth(credentials))], sink=tmp_path / "o.jsonl"
        )
    (obs,) = _rows(tmp_path)
    assert (obs.status, obs.attempt) == ("ok", 2)  # the failed renewal sent nothing, so it is not an HTTP try
    assert [(a.http_status, a.error_type) for a in obs.failed_attempts or []] == [(429, None), (None, "RenewalUnreachable")]
    assert [_bearer(r) for r in srv.requests] == ["Bearer tok-1", "Bearer tok-2"]
    assert issuer.issued == 2


async def test_concurrent_calls_share_one_renewal(tokens: tuple[TokenServer, WireServer]) -> None:
    issuer, token_server = tokens
    auth = GoogleAuth(_credentials(token_server))
    assert await auth.token() == "tok-1"
    _expire(auth._credentials)
    got: list[str] = []

    async def one() -> None:
        got.append(await auth.token())

    async with anyio.create_task_group() as tg:
        for _ in range(20):
            tg.start_soon(one)
    assert (got, issuer.issued) == (["tok-2"] * 20, 2)


async def test_a_single_401_renews_once_and_retries(tmp_path: Path, tokens: tuple[TokenServer, WireServer]) -> None:
    issuer, token_server = tokens

    def platform(request: WireRequest) -> Reply:
        if _bearer(request) == "Bearer tok-1":  # revoked server-side before it expired
            return Reply.json({"error": {"code": 401, "message": "Request had invalid authentication credentials."}}, status=401)
        return Reply.json(chat_completion("fine"))

    with serve(platform) as srv:
        ep = _endpoint(srv.base_url, GoogleAuth(_credentials(token_server)))
        await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = _rows(tmp_path)
    assert (obs.status, obs.attempt, issuer.issued) == ("ok", 2, 2)
    assert [a.http_status for a in obs.failed_attempts or []] == [401]


async def test_a_token_the_platform_echoes_is_redacted_in_logs_and_error_message(
    tmp_path: Path, tokens: tuple[TokenServer, WireServer], capsys: pytest.CaptureFixture[str]
) -> None:
    _, token_server = tokens

    def platform(request: WireRequest) -> Reply:
        token = (_bearer(request) or "").removeprefix("Bearer ")
        if token == "tok-1":  # refused, echoing the token; renewal follows
            return Reply.json({"error": {"code": 401, "message": f"Invalid credentials: {token}"}}, status=401)
        return Reply.json({"error": {"code": 400, "message": f"Bad request for {token}"}}, status=400)

    with serve(platform) as srv:
        ep = _endpoint(srv.base_url, GoogleAuth(_credentials(token_server)))
        await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = _rows(tmp_path)
    assert (obs.status, obs.http_status) == ("error", 400)
    assert obs.error_message == "Bad request for [google_access_token_1]"
    logged = [line for line in capsys.readouterr().err.splitlines() if '"attempt_failed"' in line]
    assert len(logged) == 2
    assert "Invalid credentials: [google_access_token_0]" in logged[0]
    assert "tok-" not in "".join(logged)


async def test_a_401_after_renewal_stops_the_run_keeps_finished_rows_and_resumes(
    tmp_path: Path, tokens: tuple[TokenServer, WireServer], capsys: pytest.CaptureFixture[str]
) -> None:
    _, token_server = tokens
    records = [Record(record_id=f"r{i}", content="hi") for i in range(4)]
    state = {"answered": 0, "refusing": True}

    def platform(request: WireRequest) -> Reply:
        if state["refusing"] and state["answered"] >= 2:
            return Reply.json({"error": {"code": 401, "message": "Request had invalid authentication credentials."}}, status=401)
        state["answered"] += 1
        return Reply.json(chat_completion("fine"))

    def run() -> Any:
        ep = _endpoint(srv.base_url, GoogleAuth(_credentials(token_server))).model_copy(update={"concurrency": 1})
        return buttermilk.collect(records=records, endpoints=[ep], sink=tmp_path / "o.jsonl")

    with serve(platform) as srv:
        with pytest.raises(BaseExceptionGroup) as raised:
            await run()
        assert raised.group_contains(LoginExpiredError, match="gcloud auth application-default login")
        assert sorted(o.record_id for o in _rows(tmp_path)) == ["r0", "r1"]  # finished rows are saved; the refused cell is not
        assert '"login_needs_renewing"' in capsys.readouterr().err

        state["refusing"] = False  # the login was renewed; run the same command again
        sent_before = len(srv.requests)
        await run()
        assert len(srv.requests) - sent_before == 2  # the resume asks only for the two unfinished cells
    assert sorted(o.record_id for o in _rows(tmp_path) if o.status == "ok") == ["r0", "r1", "r2", "r3"]


async def test_a_revoked_login_stops_the_run_with_a_plain_message(
    tmp_path: Path, tokens: tuple[TokenServer, WireServer], clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    issuer, token_server = tokens
    credentials = _credentials(token_server)

    def revoke() -> None:
        _expire(credentials)
        issuer.revoked = True

    clock.on_wait.append(revoke)
    rate_limited = Reply.json({"error": {"message": "quota"}}, status=429, headers={"Retry-After": "60"})
    with serve(lambda _: rate_limited) as srv, pytest.raises(BaseExceptionGroup) as raised:
        await buttermilk.collect(
            records=[Record(record_id="r1", content="hi")],
            endpoints=[_endpoint(srv.base_url, GoogleAuth(credentials))],
            sink=tmp_path / "o.jsonl",
        )
    assert raised.group_contains(LoginExpiredError, match=r"could not be renewed .*invalid_grant.*gcloud auth application-default login")
    assert len(srv.requests) == 1
    assert _rows(tmp_path) == []
    err = capsys.readouterr().err
    assert '"login_needs_renewing"' in err
    assert "tok-1" not in err


async def test_a_bad_login_fails_at_setup_and_in_dry_run_before_any_call(tmp_path: Path, tokens: tuple[TokenServer, WireServer]) -> None:
    issuer, token_server = tokens
    issuer.revoked = True
    with serve(lambda _: Reply.json(chat_completion("fine"))) as srv:
        for dry_run in (True, False):
            with pytest.raises(LoginExpiredError, match="gcloud auth application-default login"):
                await buttermilk.collect(
                    records=[Record(record_id="r1", content="hi")],
                    endpoints=[_endpoint(srv.base_url, GoogleAuth(_credentials(token_server)))],
                    sink=tmp_path / "o.jsonl",
                    dry_run=dry_run,
                )
    assert srv.requests == []
    assert list(tmp_path.iterdir()) == []


async def test_auth_google_uses_the_application_default_login_and_no_token_is_saved(
    tmp_path: Path, tokens: tuple[TokenServer, WireServer], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, token_server = tokens
    adc = tmp_path / "adc.json"
    adc.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "client",
                "client_secret": "secret",
                "refresh_token": "refresh-not-real",
            }
        )
    )
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc))
    # google-auth ignores a token_uri in the file and always asks Google's own; point that address at the local server.
    monkeypatch.setattr(google.oauth2.credentials, "_GOOGLE_OAUTH2_TOKEN_ENDPOINT", f"{token_server.base_url}/token")
    calls: list[str | None] = []
    with serve(lambda r: calls.append(_bearer(r)) or Reply.json(chat_completion("fine"))) as srv:

        async def lookup(record: Record, client: httpx.AsyncClient) -> dict[str, Any]:
            return dict((await client.post(f"{srv.base_url}/score", json={"text": record.content})).json())

        endpoints = [_endpoint(srv.base_url, "google"), buttermilk.http_endpoint(lookup, auth="google")]
        result = await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=endpoints, sink=tmp_path / "o.jsonl")
    assert calls == ["Bearer tok-1", "Bearer tok-2"]  # one login per endpoint
    assert [e.operational_policy["auth"] for e in result.manifest.endpoints.values()] == ["google", "google"]
    rows = _rows(tmp_path)
    assert [o.status for o in rows] == ["ok", "ok"]
    saved = "".join(o.model_dump_json() for o in rows) + result.manifest.model_dump_json() + capsys.readouterr().err
    assert "tok-" not in saved
    assert "refresh-not-real" not in saved
