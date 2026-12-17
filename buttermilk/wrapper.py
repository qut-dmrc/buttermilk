# SPDX-License-Identifier: GPL-3.0-or-later
"""Generic httpx ObservableWrapper and Python http_endpoint(...) helper."""

from __future__ import annotations

import copy
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from httpx_retries import Retry, RetryTransport

from buttermilk.adapters.openai import OpenAIAdapter
from buttermilk.config import BackoffConfig, placeholder_values, redact, require_clean_credential, resolve_env_placeholders
from buttermilk.schemas import (
    Observation,
    ObservationRecordRef,
    Record,
    RunManifest,
    assert_no_reference_fields,
)
from buttermilk.telemetry import get_logger, record_span

HTTPHandler = Callable[[Record, httpx.AsyncClient], Awaitable[dict[str, Any] | list[Any] | str]]


class _CapturedWireError(Exception):
    """Internal carrier preserving untouched wire raw_response when response parsing fails."""

    def __init__(self, raw_response: dict[str, Any] | list[Any] | str, cause: Exception, attempt: int | None) -> None:
        super().__init__(str(cause))
        self.raw_response = raw_response
        self.cause = cause
        self.attempt = attempt


def _attempt(response: httpx.Response) -> int | None:
    """Tries made for this response, from the Retry that httpx-retries attaches to it; None if it did not go through RetryTransport."""
    retry = response.extensions.get("retry")
    return retry.attempts_made + 1 if isinstance(retry, Retry) else None


def _decode_wire_body(response: httpx.Response) -> dict[str, Any] | list[Any] | str:
    """Decode a 2xx body, keeping the exact wire text when it is not a JSON object or array."""
    text = response.text
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _CapturedWireError(text, exc, _attempt(response)) from exc
    if isinstance(decoded, (dict, list)):
        return decoded
    msg = f"Response body is JSON {type(decoded).__name__}, expected an object or array"
    raise _CapturedWireError(text, TypeError(msg), _attempt(response))


def _extract_error_raw_response(exc: httpx.HTTPStatusError) -> dict[str, Any] | list[Any] | str | None:
    try:
        decoded = exc.response.json()
        if isinstance(decoded, (dict, list)):
            return decoded
    except Exception:
        pass
    text = exc.response.text
    return text if text else None


def build_http_client(
    *, headers: dict[str, str], policy: BackoffConfig, concurrency: int, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    """Create an AsyncClient that retries through httpx-retries, with the policy's timeout and a pool sized to concurrency.

    httpx-retries retries 408/429/500/502/503/504 and connect/read timeouts and network errors (POST included here), honours
    Retry-After up to max_delay_s, and hands back the last response or the original httpx exception once retries run out.
    """
    retry = Retry(
        total=policy.max_attempts - 1,
        allowed_methods=[*Retry.RETRYABLE_METHODS, "POST"],
        status_forcelist=[408, 429, 500, 502, 503, 504],
        backoff_factor=policy.initial_delay_s / 2,  # first wait is at most initial_delay_s, then doubles (full jitter)
        max_backoff_wait=policy.max_delay_s,
    )
    inner = transport or httpx.AsyncHTTPTransport(limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency))
    return httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(policy.timeout_s), transport=RetryTransport(transport=inner, retry=retry))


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
        # label -> secret value, removed from every error_message this wrapper records (raw_response stays untouched).
        self._extra_redactions = dict(redactions or {})
        if api_key:
            self._extra_redactions.setdefault("[api_key]", api_key)

    def secret_values(self) -> dict[str, str]:
        """Every resolved value of a ${VAR} in base_url or headers, plus the api_key, keyed by a printable label."""
        return {**placeholder_values([self.base_url, self.headers]), **self._extra_redactions}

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
    ) -> tuple[dict[str, Any] | list[Any] | str, dict[str, Any] | None, dict[str, Any] | None, str, int | None]:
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
                raise _CapturedWireError(wire_snapshot, exc, _attempt(response)) from exc
            return (
                wire_snapshot,
                parsed.parsed_output,
                parsed.usage,
                parsed.provider_model_id or self.provider_model_id,
                _attempt(response),
            )

        if self.fn is None:
            msg = f"Endpoint {self.endpoint_id!r} missing callable fn"
            raise RuntimeError(msg)
        raw_out = await self.fn(record, client)
        if not isinstance(raw_out, (dict, list, str)):
            msg = f"http_endpoint callable {self.endpoint_id!r} returned {type(raw_out).__name__}; expected decoded JSON (dict or list) or str"
            raise TypeError(msg)
        # The callable owns its responses, so how many tries they took is not visible here.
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
        error_type: str | None,
        error_message: str | None,
        latency_ms: int,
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
            error_type=error_type,
            error_message=error_message,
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
        int | None,
        dict[str, Any] | list[Any] | str | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
        str,
        str | None,
        str | None,
    ]:
        raw_response: dict[str, Any] | list[Any] | str | None = None
        usage: dict[str, Any] | None = None
        attempt: int | None = None
        try:
            raw_response, parsed_output, usage, provider_model_id, attempt = await self._invoke_once(
                record,
                manifest,
                active_client,
                resolved_headers,
                system_block=system_block,
                prompt_template=prompt_template,
                criterion=criterion,
                output_schema=output_schema,
            )
            return "ok", attempt, raw_response, parsed_output, usage, provider_model_id, None, None
        except httpx.HTTPStatusError as exc:
            attempt = _attempt(exc.response)
            raw_response = _extract_error_raw_response(exc)
            error_type, error_message = type(exc).__name__, str(exc)
        except _CapturedWireError as exc:
            attempt = exc.attempt
            raw_response = exc.raw_response
            error_type, error_message = type(exc.cause).__name__, str(exc.cause)
            # Tokens were billed even though the output was unusable; keep cost accounting complete.
            raw_usage = raw_response.get("usage") if isinstance(raw_response, dict) else None
            usage = copy.deepcopy(raw_usage) if isinstance(raw_usage, dict) else None
        except Exception as exc:
            error_type, error_message = type(exc).__name__, str(exc)
        # httpx puts the request URL (and any ${VAR} resolved into it) in its messages; user code may echo headers.
        error_message = redact(error_message, self.secret_values())
        return "error", attempt, raw_response, None, usage, self.provider_model_id, error_type, error_message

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
        owns_client = client is None
        active_client = client or build_http_client(headers=resolved_headers, policy=policy, concurrency=1)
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
                status, attempt, raw_response, parsed_output, usage, provider_model_id, error_type, error_message = await self._invoke_and_capture(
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
            if owns_client:
                await active_client.aclose()

        latency_ms = max(0, int((time.monotonic() - t0) * 1000))
        obs = self._build_observation(
            record,
            manifest,
            provider_model_id=provider_model_id,
            prompt_id=prompt_id,
            criterion=criterion,
            request_hash=request_hash,
            repeat_idx=repeat_idx,
            attempt=attempt,
            status=status,
            raw_response=raw_response,
            parsed_output=parsed_output,
            usage=usage,
            error_type=error_type,
            error_message=error_message,
            latency_ms=latency_ms,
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
    )
