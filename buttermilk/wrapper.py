# SPDX-License-Identifier: GPL-3.0-or-later
"""Generic httpx ObservableWrapper and Python http_endpoint(...) helper."""

from __future__ import annotations

import copy
import json
import random
import socket
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, NamedTuple

import anyio
import httpx
from httpx_retries import Retry, RetryTransport

from buttermilk.adapters.openai import InvalidOutput, OpenAIAdapter, ProviderError, Refusal
from buttermilk.auth import GoogleAuth, LoginExpiredError, resolve_auth
from buttermilk.config import BackoffConfig, placeholder_values, redact, require_clean_credential, resolve_env_placeholders
from buttermilk.cost import ModelPricing, observation_cost
from buttermilk.schemas import (
    ErrorClass,
    FailedAttempt,
    Observation,
    ObservationRecordRef,
    Record,
    RunManifest,
    SentRequest,
    assert_no_reference_fields,
)
from buttermilk.telemetry import get_logger, record_span

HTTPHandler = Callable[[Record, httpx.AsyncClient], Awaitable[dict[str, Any] | list[Any] | str]]


class _CapturedWireError(Exception):
    """Internal carrier preserving untouched wire raw_response when response parsing fails."""

    def __init__(self, raw_response: dict[str, Any] | list[Any] | str, cause: Exception, response: httpx.Response) -> None:
        super().__init__(str(cause))
        self.raw_response = raw_response
        self.cause = cause
        self.response_headers = _response_headers(response)


def _response_headers(response: httpx.Response) -> dict[str, str]:
    """Every response header as received (repeated ones comma-joined by httpx), except Set-Cookie, a credential."""
    return {name: value for name, value in response.headers.items() if name.lower() != "set-cookie"}


def _decode_body(content: bytes) -> dict[str, Any] | list[Any] | str | None:
    """A body as JSON when it is a JSON object or array, else its text (undecodable bytes escaped, never dropped)."""
    if not content:
        return None
    with suppress(ValueError):
        decoded = json.loads(content)
        if isinstance(decoded, (dict, list)):
            return decoded
    return content.decode("utf-8", errors="backslashreplace")


@dataclass
class _CallLog:
    """Every request and try one observation makes, noted by _RecordingTransport and _Retry as they happen."""

    logger: Any
    secret_values: Callable[[], dict[str, str]]  # asked each time: a login's token may be renewed during the call

    @property
    def secrets(self) -> dict[str, str]:
        return self.secret_values()

    tries: int = 0
    requests: list[SentRequest] = field(default_factory=list)
    failed: list[FailedAttempt] = field(default_factory=list)
    _by_outcome: dict[int, FailedAttempt] = field(default_factory=dict)
    _unlogged: dict[int, tuple[int | None, str | None]] = field(default_factory=dict)  # id(failed) -> (try number, message)

    def tried(self, request: httpx.Request, started_at: datetime, outcome: httpx.Response | Exception, *, sent: bool = True) -> None:
        self.tries += sent
        if (index := request.extensions.get("buttermilk_request_index")) is None:  # first try of this request
            index = request.extensions["buttermilk_request_index"] = len(self.requests)
            url = redact(str(request.url.copy_with(query=None, fragment=None)), self.secrets)
            self.requests.append(SentRequest(method=request.method, url=url, body=_decode_body(request.content)))
        if isinstance(outcome, httpx.Response):
            if outcome.status_code < 400:
                return
            headers = {name: redact(value, self.secrets) for name, value in _response_headers(outcome).items()}
            failed = FailedAttempt(
                request=index, started_at=started_at, http_status=outcome.status_code, response_headers=headers, body=_decode_body(outcome.content)
            )
            message = _platform_message(failed.body if not isinstance(failed.body, list) else None)
            message = redact(message, self.secrets) if message is not None else None
        else:
            message = redact(str(outcome), self.secrets)
            failed = FailedAttempt(request=index, started_at=started_at, error_type=type(outcome).__name__, error_message=message)
        self.failed.append(failed)
        self._by_outcome[id(outcome)] = failed
        self._unlogged[id(failed)] = (self.tries if sent else None, message)

    def waiting(self, outcome: httpx.Response | Exception, wait_s: float, waited_s: float) -> None:
        """Note the wait that follows a failed try, and log the try with it before the wait starts."""
        if (failed := self._by_outcome.pop(id(outcome), None)) is not None:
            failed.wait_s = wait_s
            self._log(failed, waited_s=waited_s)

    def finish(self) -> None:
        """Log the failed tries no wait followed (the last one, or one that was not retried)."""
        for failed in self.failed:
            self._log(failed)

    def _log(self, failed: FailedAttempt, **extra: float) -> None:
        if (entry := self._unlogged.pop(id(failed), None)) is not None:
            try_number, message = entry
            self.logger.warning(
                "attempt_failed",
                try_number=try_number,
                http_status=failed.http_status,
                error_type=failed.error_type,
                message=message,
                wait_s=failed.wait_s,
                **extra,
            )


_CALL_LOG: ContextVar[_CallLog | None] = ContextVar("buttermilk_call_log", default=None)
_sleep = anyio.sleep  # the clock, replaced in tests


class _RecordingTransport(httpx.AsyncBaseTransport):
    """Sits under the retry layer, so it sees every try: reads each response in full and notes it on the call's log."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        log, started_at = _CALL_LOG.get(), datetime.now(tz=UTC)
        await request.aread()  # an upload or streamed body, read once: recordable, and the same bytes on every retry
        try:
            response = await self._inner.handle_async_request(request)
            await response.aread()
        except Exception as exc:
            if log is not None:
                log.tried(request, started_at, exc)
            raise
        if log is not None:
            log.tried(request, started_at, response)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


class _AuthTransport(httpx.AsyncBaseTransport):
    """Adds the login to every try, under the retry layer, so a retry sent after a long wait carries a fresh token.

    Drives any httpx.Auth flow (GoogleAuth: one renewal and one resend on a 401). Failing to get a token is recorded as
    a failed try of the request that needed it; nothing was sent, so it does not count as an HTTP try.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport, auth: httpx.Auth) -> None:
        self._inner, self._auth = inner, auth

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        flow = self._auth.async_auth_flow(request)
        started_at = datetime.now(tz=UTC)
        try:
            request = await flow.__anext__()
        except Exception as exc:
            self._failed(request, started_at, exc)
            raise
        while True:
            response = await self._inner.handle_async_request(request)
            started_at = datetime.now(tz=UTC)
            try:
                request = await flow.asend(response)
            except StopAsyncIteration:
                return response
            except LoginExpiredError:
                _log_login_failure(request)
                raise
            except Exception as exc:
                self._failed(request, started_at, exc)
                raise
            await response.aclose()

    @staticmethod
    def _failed(request: httpx.Request, started_at: datetime, exc: Exception) -> None:
        if (log := _CALL_LOG.get()) is not None:
            log.tried(request, started_at, exc, sent=False)
        if isinstance(exc, LoginExpiredError):
            _log_login_failure(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _log_login_failure(request: httpx.Request) -> None:
    if (log := _CALL_LOG.get()) is not None:
        log.logger.error("login_needs_renewing", url=redact(str(request.url.copy_with(query=None, fragment=None)), log.secrets))


class _StopRetrying(Exception):  # noqa: N818 - carries the response to hand back, not an error
    def __init__(self, response: httpx.Response) -> None:
        super().__init__()
        self.response = response


class _Retry(Retry):
    """httpx-retries, changed where it does not do what we need; it still decides what is retryable and parses Retry-After.

    - A server's Retry-After is obeyed in full (the library caps it at max_backoff_wait), even above max_delay_s.
      Without one, the base wait is initial_delay_s doubled once per earlier wait (counted, not derived from elapsed
      time, so a long Retry-After does not inflate it), capped at max_delay_s: 5, 10, 20, 40, 60, 60 ... s. Each is
      then jittered down by up to backoff_jitter of itself, so the cap is never exceeded and workers drift apart.
    - total_timeout (max_wait_s) is a call's whole waiting budget; None means no limit.
    - 429s do not use up `total`, the retries for 408, 5xx, timeouts and network errors (a retried timeout may be
      billed again); they are limited by the wait budget alone.
    - When a budget (total_timeout) is set and the next wait would overrun it, the response or error is handed back
      at once. The library would shorten the wait to what is left and send before the server allowed.
    """

    max_delay_s: float = 60.0
    waits: int = 0  # waits made so far in this call; carried across the copy increment() makes

    def increment(self) -> Retry:
        new = super().increment()
        if isinstance(new, _Retry):
            new.max_delay_s, new.waits = self.max_delay_s, self.waits
        return new

    def is_exhausted(self) -> bool:
        return False  # decided in asleep, where the failed response is known

    async def asleep(self, response: httpx.Response | Exception) -> None:
        log = _CALL_LOG.get()
        if isinstance(response, httpx.Response) and response.status_code == 429:
            self.attempts_made -= 1  # undo increment(): rate limits spend only the wait budget
        elif self.attempts_made > self.total:
            self._stop(response, log, reason="max_attempts")
        wait = self._next_wait(response)
        if self.total_timeout is not None and self.elapsed_sleep + wait > self.total_timeout:
            self._stop(response, log, reason="max_wait_s", wait_s=wait, waited_s=self.elapsed_sleep)
        if log is not None:
            log.waiting(response, wait, waited_s=self.elapsed_sleep + wait)
        await _sleep(wait)
        self.elapsed_sleep += wait
        self.waits += 1

    def _next_wait(self, response: httpx.Response | Exception) -> float:
        retry_after = response.headers.get("Retry-After", "").strip() if isinstance(response, httpx.Response) else ""
        with suppress(ValueError):
            if retry_after and (seconds := self.parse_retry_after(retry_after)) > 0:
                return seconds
        base = min(self.max_delay_s, self.backoff_factor * 2 ** min(self.waits, 64))  # the exponent is clamped: floats stay finite
        return base * random.uniform(1 - self.backoff_jitter, 1)

    @staticmethod
    def _stop(response: httpx.Response | Exception, log: _CallLog | None, *, reason: str, **detail: float) -> None:
        if log is not None:
            log.logger.warning("retry_stopped", reason=reason, **detail)
        if isinstance(response, Exception):
            raise response
        raise _StopRetrying(response)


class _RetryTransport(RetryTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await super().handle_async_request(request)
        except _StopRetrying as stop:
            return stop.response


# TCP keepalive notices a connection whose peer has gone silently (no data, no close) while we wait for a long
# generation: after 60 s idle, probes every 15 s, dropped after 4 unanswered (about 2 minutes). Options the platform
# lacks are skipped; SO_KEEPALIVE alone falls back to the OS's own timings.
_KEEPALIVE = [
    (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    *(
        (socket.IPPROTO_TCP, getattr(socket, name), value)
        for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 15), ("TCP_KEEPCNT", 4))
        if hasattr(socket, name)
    ),
]


def _decode_wire_body(response: httpx.Response) -> dict[str, Any] | list[Any] | str:
    """Decode a 2xx body, keeping the exact wire text when it is not a JSON object or array."""
    text = response.text
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _CapturedWireError(text, exc, response) from exc
    if isinstance(decoded, (dict, list)):
        return decoded
    msg = f"Response body is JSON {type(decoded).__name__}, expected an object or array"
    raise _CapturedWireError(text, TypeError(msg), response)


def _extract_error_raw_response(exc: httpx.HTTPStatusError) -> dict[str, Any] | list[Any] | str | None:
    try:
        decoded = exc.response.json()
        if isinstance(decoded, (dict, list)):
            return decoded
    except Exception:
        pass
    text = exc.response.text
    return text if text else None


class ErrorInfo(NamedTuple):
    error_class: ErrorClass
    error_type: str | None
    error_message: str
    http_status: int | None


def _platform_message(body: dict[str, Any] | list[Any] | str | None) -> str | None:
    """The platform's own message in an error body: error.message, error (a string), message, or the body text."""
    if isinstance(body, str):
        return body.strip() or None
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return error["message"]
    if isinstance(error, str):
        return error
    return body["message"] if isinstance(body.get("message"), str) else None


def _classify_2xx(cause: Exception) -> ErrorInfo:
    """Class a failure on a 2xx body by which step of reading it failed."""
    if isinstance(cause, ProviderError):
        return ErrorInfo("provider", cause.code, str(cause), None)
    if isinstance(cause, Refusal):
        return ErrorInfo("refusal", cause.signal, str(cause), None)
    if isinstance(cause, InvalidOutput):  # a chat completion arrived; its content is the model's (unusable) answer
        return ErrorInfo("invalid_output", type(cause.cause).__name__, str(cause), None)
    if isinstance(cause, (ValueError, TypeError)):  # the body is not JSON, not an object, or not a chat completion
        return ErrorInfo("invalid_response", type(cause).__name__, str(cause), None)
    return ErrorInfo("other", type(cause).__name__, str(cause), None)


def classify_error(exc: Exception) -> ErrorInfo:
    """Class a failed call by where it failed (never by message text), keeping the platform's own values."""
    if isinstance(exc, _CapturedWireError):  # a 2xx body arrived
        return _classify_2xx(exc.cause)
    if isinstance(exc, httpx.HTTPStatusError):  # httpx's own message adds the URL and hides the platform's
        status = exc.response.status_code
        message = _platform_message(_extract_error_raw_response(exc)) or exc.response.reason_phrase
        return ErrorInfo("http", str(status), message, status)
    if isinstance(exc, httpx.RequestError):  # no HTTP response arrived
        return ErrorInfo("connection", type(exc).__name__, str(exc), None)
    return ErrorInfo("other", type(exc).__name__, str(exc), None)


def build_http_client(
    *,
    headers: dict[str, str],
    policy: BackoffConfig,
    concurrency: int,
    transport: httpx.AsyncBaseTransport | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """Create an AsyncClient that retries 408/429/5xx, timeouts and network errors (POST included) as BackoffConfig says.

    Layers: httpx-retries (as _Retry) over _AuthTransport (if auth is set) over _RecordingTransport over the network. Connecting has a time limit; waiting
    for the answer has none unless read_timeout_s is set; waiting for a free connection in our own pool never times out.
    """
    retry = _Retry(
        total=policy.max_attempts - 1,
        allowed_methods=[*Retry.RETRYABLE_METHODS, "POST"],
        status_forcelist=[408, 429, 500, 502, 503, 504, 529],  # 529: "overloaded" (Anthropic)
        backoff_factor=policy.initial_delay_s,
        backoff_jitter=0.5,
        total_timeout=policy.max_wait_s,
    )
    retry.max_delay_s = policy.max_delay_s
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    inner = transport or httpx.AsyncHTTPTransport(limits=limits, socket_options=_KEEPALIVE)
    timeout = httpx.Timeout(connect=policy.connect_timeout_s, read=policy.read_timeout_s, write=None, pool=None)
    tries: httpx.AsyncBaseTransport = _RecordingTransport(inner)
    if auth is not None:
        tries = _AuthTransport(tries, auth)
    return httpx.AsyncClient(headers=headers, timeout=timeout, transport=_RetryTransport(transport=tries, retry=retry))


class ObservableWrapper:
    """Generic httpx observable wrapper constructing Observation once per call."""

    def __init__(
        self,
        *,
        endpoint_id: str,
        endpoint_kind: Literal["llm", "cots", "rest"],
        model_alias: str,
        base_url: str | None = None,
        provider_model_id: str | None = None,
        headers: dict[str, str] | None = None,
        reference_fields: Sequence[str] = (),
        repeats: int | None = None,
        concurrency: int | None = None,
        backoff: BackoffConfig | None = None,
        adapter: OpenAIAdapter | None = None,
        api_key: str | None = None,
        fn: HTTPHandler | None = None,
        redactions: Mapping[str, str] | None = None,
        pricing: ModelPricing | None = None,
        auth: httpx.Auth | None = None,
    ) -> None:
        self.endpoint_id = endpoint_id
        self.endpoint_kind = endpoint_kind
        self.model_alias = model_alias
        self.base_url = base_url
        self.provider_model_id = provider_model_id or endpoint_id
        self.headers = dict(headers or {})
        self.reference_fields = tuple(reference_fields)
        self.repeats = repeats
        self.concurrency = concurrency
        self.backoff = backoff
        self.adapter = adapter
        self.api_key = api_key
        self.fn = fn
        self.pricing = pricing
        self.auth = auth
        if auth is not None and (api_key or any(key.lower() == "authorization" for key in self.headers)):
            msg = f"Endpoint {endpoint_id!r}: auth supplies the Authorization header; do not also set api_key or an Authorization header"
            raise ValueError(msg)
        # label -> secret value, removed from every error_message this wrapper records (raw_response stays untouched).
        self._extra_redactions = dict(redactions or {})
        if api_key:
            self._extra_redactions.setdefault("[api_key]", api_key)

    def secret_values(self) -> dict[str, str]:
        """Every resolved value of a ${VAR} in base_url or headers, the api_key and a login's tokens, keyed by a printable label."""
        tokens = self.auth.secrets() if isinstance(self.auth, GoogleAuth) else {}
        return {**placeholder_values([self.base_url, self.headers]), **self._extra_redactions, **tokens}

    def resolve_runtime_headers(self) -> dict[str, str]:
        """Resolve header ${ENV_VAR} placeholders ephemerally in memory."""
        resolved: dict[str, str] = {}
        if self.api_key:
            resolved["Authorization"] = f"Bearer {self.api_key}"
        for key, template in self.headers.items():
            value = str(resolve_env_placeholders(template))
            require_clean_credential(value, template=template, what=f"header {key!r} of endpoint {self.endpoint_id!r}")
            resolved[str(key)] = value
        return resolved

    async def _invoke_once(
        self,
        record: Record,
        manifest: RunManifest,
        client: httpx.AsyncClient,
        resolved_headers: dict[str, str],
        *,
        system_block: str,
        prompt_template: str | None,
        criterion: str | None,
        output_schema: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | list[Any] | str, dict[str, Any] | None, dict[str, Any] | None, str, dict[str, str] | None]:
        if self.endpoint_kind == "llm":
            if self.adapter is None:
                msg = f"LLM endpoint {self.endpoint_id!r} missing OpenAIAdapter"
                raise RuntimeError(msg)
            payload = self.adapter.build_payload(
                record,
                manifest,
                system_block=system_block,
                prompt_template=prompt_template,
                criterion=criterion,
                output_schema=output_schema,
            )
            response = await client.post(
                self.adapter.chat_completions_url(),
                json=payload,
                headers=resolved_headers,
            )
            response.raise_for_status()
            wire = _decode_wire_body(response)
            wire_snapshot = copy.deepcopy(wire)
            try:
                if not isinstance(wire, dict):
                    msg = f"Chat completion body must be a JSON object, got {type(wire).__name__}"
                    raise TypeError(msg)
                parsed = self.adapter.parse_response(wire, output_schema=output_schema)
            except Exception as exc:
                raise _CapturedWireError(wire_snapshot, exc, response) from exc
            return (
                wire_snapshot,
                parsed.parsed_output,
                parsed.usage,
                parsed.provider_model_id or self.provider_model_id,
                _response_headers(response),
            )

        if self.fn is None:
            msg = f"Endpoint {self.endpoint_id!r} missing callable fn"
            raise RuntimeError(msg)
        raw_out = await self.fn(record, client)
        if not isinstance(raw_out, (dict, list, str)):
            msg = f"http_endpoint callable {self.endpoint_id!r} returned {type(raw_out).__name__}; expected decoded JSON (dict or list) or str"
            raise TypeError(msg)
        # The callable owns its responses; its requests and failed tries are recorded under the retry layer.
        return copy.deepcopy(raw_out), None, None, self.provider_model_id, None

    def _build_observation(
        self,
        record: Record,
        manifest: RunManifest,
        *,
        provider_model_id: str,
        prompt_id: str | None,
        criterion: str | None,
        request_hash: str | None,
        repeat_idx: int,
        attempt: int | None,
        status: Literal["ok", "error"],
        raw_response: dict[str, Any] | list[Any] | str | None,
        parsed_output: dict[str, Any] | None,
        usage: dict[str, Any] | None,
        error: ErrorInfo | None,
        response_headers: dict[str, str] | None,
        latency_ms: int,
        log: _CallLog,
    ) -> Observation:
        return Observation(
            observation_id=uuid.uuid4().hex,
            run_id=manifest.run_id,
            manifest_id=manifest.manifest_id,
            record_id=record.record_id,
            record_hash=record.record_hash,
            record_hashes=[ObservationRecordRef(record_id=record.record_id, record_hash=record.record_hash)],
            endpoint_id=self.endpoint_id,
            endpoint_kind=self.endpoint_kind,
            model_alias=self.model_alias,
            provider_model_id=provider_model_id,
            prompt_id=prompt_id if self.endpoint_kind == "llm" else None,
            criterion=criterion if self.endpoint_kind == "llm" else None,
            request_hash=request_hash if self.endpoint_kind == "llm" else None,
            repeat_idx=repeat_idx,
            attempt=attempt,
            status=status,
            raw_response=raw_response,
            parsed_output=parsed_output,
            usage=usage,
            **(observation_cost(usage, self.pricing) if self.endpoint_kind == "llm" else {}),
            error_class=error.error_class if error else None,
            error_type=error.error_type if error else None,
            error_message=error.error_message if error else None,
            http_status=error.http_status if error else None,
            response_headers=response_headers,
            requests=log.requests or None,
            failed_attempts=log.failed or None,
            latency_ms=latency_ms,
            observed_at=datetime.now(tz=UTC),
        )

    async def _invoke_and_capture(
        self,
        record: Record,
        manifest: RunManifest,
        active_client: httpx.AsyncClient,
        resolved_headers: dict[str, str],
        *,
        system_block: str,
        prompt_template: str | None,
        criterion: str | None,
        output_schema: dict[str, Any] | None,
    ) -> tuple[
        Literal["ok", "error"],
        dict[str, Any] | list[Any] | str | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
        str,
        ErrorInfo | None,
        dict[str, str] | None,
    ]:
        raw_response: dict[str, Any] | list[Any] | str | None = None
        usage: dict[str, Any] | None = None
        response_headers: dict[str, str] | None = None
        failure: Exception
        try:
            raw_response, parsed_output, usage, provider_model_id, response_headers = await self._invoke_once(
                record,
                manifest,
                active_client,
                resolved_headers,
                system_block=system_block,
                prompt_template=prompt_template,
                criterion=criterion,
                output_schema=output_schema,
            )
            return "ok", raw_response, parsed_output, usage, provider_model_id, None, response_headers
        except httpx.HTTPStatusError as exc:
            raw_response = _extract_error_raw_response(exc)
            response_headers = _response_headers(exc.response)
            failure = exc
        except _CapturedWireError as exc:
            raw_response = exc.raw_response
            response_headers = exc.response_headers
            failure = exc
            # Tokens were billed even though the output was unusable; keep cost accounting complete.
            raw_usage = raw_response.get("usage") if isinstance(raw_response, dict) else None
            usage = copy.deepcopy(raw_usage) if isinstance(raw_usage, dict) else None
        except LoginExpiredError:
            raise  # stops the run: every further call would fail the same way
        except Exception as exc:
            failure = exc
        error = classify_error(failure)
        # httpx puts the request URL (and any ${VAR} resolved into it) in its messages; user code may echo headers.
        error = error._replace(error_message=redact(error.error_message, self.secret_values()))
        return "error", raw_response, None, usage, self.provider_model_id, error, response_headers

    async def call(
        self,
        record: Record,
        manifest: RunManifest,
        *,
        client: httpx.AsyncClient | None = None,
        system_block: str = "",
        prompt_id: str | None = None,
        prompt_template: str | None = None,
        criterion: str | None = None,
        output_schema: dict[str, Any] | None = None,
        request_hash: str | None = None,
        repeat_idx: int = 0,
    ) -> Observation:
        """Execute one observation call with reference guard and untouched raw_response (retries happen in the client)."""
        assert_no_reference_fields(record, self.reference_fields)
        resolved_headers = self.resolve_runtime_headers()
        policy = self.backoff or BackoffConfig()
        logger = get_logger(run_id=manifest.run_id, endpoint=self.endpoint_id)

        t0 = time.monotonic()
        log = _CallLog(logger=logger.bind(record_id=record.record_id), secret_values=self.secret_values)
        log_token = _CALL_LOG.set(log)
        owns_client = client is None
        active_client = client or build_http_client(headers=resolved_headers, policy=policy, concurrency=1, auth=self.auth)
        if not owns_client and resolved_headers:
            for h_key, h_val in resolved_headers.items():
                active_client.headers.setdefault(h_key, h_val)

        try:
            with record_span(
                "buttermilk.observation.call",
                {
                    "run_id": manifest.run_id,
                    "endpoint_id": self.endpoint_id,
                    "endpoint_kind": self.endpoint_kind,
                    "record_id": record.record_id,
                },
            ):
                status, raw_response, parsed_output, usage, provider_model_id, error, response_headers = await self._invoke_and_capture(
                    record,
                    manifest,
                    active_client,
                    resolved_headers,
                    system_block=system_block,
                    prompt_template=prompt_template,
                    criterion=criterion,
                    output_schema=output_schema,
                )
        finally:
            _CALL_LOG.reset(log_token)
            log.finish()
            if owns_client:
                await active_client.aclose()

        latency_ms = max(0, int((time.monotonic() - t0) * 1000))
        if response_headers is not None:  # a server may echo our key or token back in a header
            secrets = self.secret_values()
            response_headers = {name: redact(value, secrets) for name, value in response_headers.items()}
        obs = self._build_observation(
            record,
            manifest,
            provider_model_id=provider_model_id,
            prompt_id=prompt_id,
            criterion=criterion,
            request_hash=request_hash,
            repeat_idx=repeat_idx,
            attempt=(log.tries or None) if self.endpoint_kind == "llm" else None,
            status=status,
            raw_response=raw_response,
            parsed_output=parsed_output,
            usage=usage,
            error=error,
            response_headers=response_headers,
            latency_ms=latency_ms,
            log=log,
        )
        logger.info(
            "observation_recorded",
            record_id=record.record_id,
            record_hashes=[record.record_hash],
            status=obs.status,
            attempt=obs.attempt,
            latency_ms=obs.latency_ms,
        )
        return obs


def http_endpoint(
    fn: HTTPHandler,
    *,
    endpoint_id: str | None = None,
    endpoint_kind: Literal["cots", "rest"] = "rest",
    model_alias: str | None = None,
    base_url: str | None = None,
    provider_model_id: str | None = None,
    headers: dict[str, str] | None = None,
    reference_fields: Sequence[str] = (),
    repeats: int | None = None,
    concurrency: int | None = None,
    backoff: BackoffConfig | None = None,
    auth: Literal["google"] | httpx.Auth | None = None,
) -> ObservableWrapper:
    """Wrap an async COTS or REST/GraphQL callable in a generic ObservableWrapper.

    The endpoint's config_hash (its identity for backfill) covers endpoint_id, kind, base_url, provider_model_id,
    reference_fields and header templates, not ``fn`` itself: if you change what the callable does, give it a new
    endpoint_id, or backfill will count earlier rows as done.
    """
    resolved_id = endpoint_id or fn.__name__
    return ObservableWrapper(
        endpoint_id=resolved_id,
        endpoint_kind=endpoint_kind,
        model_alias=model_alias or resolved_id,
        base_url=base_url,
        provider_model_id=provider_model_id or resolved_id,
        headers=headers,
        reference_fields=reference_fields,
        repeats=repeats,
        concurrency=concurrency,
        backoff=backoff,
        fn=fn,
        auth=resolve_auth(auth),
    )
