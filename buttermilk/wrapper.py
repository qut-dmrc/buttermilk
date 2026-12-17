# SPDX-License-Identifier: GPL-3.0-or-later
"""Generic httpx ObservableWrapper and Python http_endpoint(...) helper."""

from __future__ import annotations

import copy
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import anyio
import httpx

from buttermilk.adapters.openai import OpenAIAdapter
from buttermilk.config import (
    BackoffConfig,
    credential_placeholder_labels,
    credential_query_placeholder_labels,
    is_credential_header,
    placeholder_values,
    redact,
    require_clean_credential,
    resolve_env_placeholders,
)
from buttermilk.schemas import (
    Observation,
    ObservationRecordRef,
    Record,
    RunManifest,
    assert_no_reference_fields,
)
from buttermilk.telemetry import get_logger, record_span

HTTPHandler = Callable[[Record, httpx.AsyncClient], Awaitable[dict[str, Any] | list[Any] | str]]
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class _CapturedWireError(Exception):
    """Internal carrier preserving untouched wire raw_response when response parsing fails."""

    def __init__(self, raw_response: dict[str, Any] | list[Any] | str, cause: Exception) -> None:
        super().__init__(str(cause))
        self.raw_response = raw_response
        self.cause = cause


def _decode_wire_body(response: httpx.Response) -> dict[str, Any] | list[Any] | str:
    """Decode a 2xx body, keeping the exact wire text when it is not a JSON object or array."""
    text = response.text
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _CapturedWireError(text, exc) from exc
    if isinstance(decoded, (dict, list)):
        return decoded
    msg = f"Response body is JSON {type(decoded).__name__}, expected an object or array"
    raise _CapturedWireError(text, TypeError(msg))


def _extract_error_raw_response(exc: httpx.HTTPStatusError) -> dict[str, Any] | list[Any] | str | None:
    try:
        decoded = exc.response.json()
        if isinstance(decoded, (dict, list)):
            return decoded
    except Exception:
        pass
    text = exc.response.text
    return text if text else None


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date) into seconds, or None if absent/invalid."""
    value = response.headers.get("Retry-After")
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(tz=UTC)).total_seconds())


def _backoff_delay(policy: BackoffConfig, attempt: int, retry_after: float | None = None) -> float:
    """Exponential backoff, raised to any server Retry-After, never above max_delay_s."""
    delay = policy.initial_delay_s * (2 ** (attempt - 1))
    if retry_after is not None:
        delay = max(delay, retry_after)
    return min(policy.max_delay_s, delay)


def build_http_client(
    *, headers: dict[str, str], policy: BackoffConfig, concurrency: int, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    """Create an AsyncClient whose timeout and pool size follow the operational policy (not httpx's 5 s / 100 defaults)."""
    kwargs: dict[str, Any] = {
        "headers": headers,
        "timeout": httpx.Timeout(policy.timeout_s),
        "limits": httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
    }
    if transport is not None:
        kwargs["transport"] = transport
    return httpx.AsyncClient(**kwargs)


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

    def secret_values(self) -> tuple[dict[str, str], set[str]]:
        """Return (label -> resolved value, credential labels) for every ${VAR} in base_url and headers and the api_key.

        Credential labels (the api_key and anything in a credential header such as Authorization or X-Api-Key,
        including literal values) are redacted whatever their length.
        """
        values = {**placeholder_values([self.base_url, self.headers]), **self._extra_redactions}
        # A ${VAR} whose name says credential (GW_KEY, DB_PASS, ACCESS_ID, ...) is one wherever it is used.
        # So is a ${VAR} that is the value of a credential-named query parameter (?key=${VAR}, &access_token=${VAR}).
        always = set(self._extra_redactions) | credential_placeholder_labels(values) | credential_query_placeholder_labels(self.base_url)
        for name, template in self.headers.items():
            if is_credential_header(name):
                found = placeholder_values(template)
                values.update(found)
                always.update(found)
                if not found:  # a literal credential written into the config
                    values[f"[header {name}]"] = template
                    always.add(f"[header {name}]")
        return values, always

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
    ) -> tuple[dict[str, Any] | list[Any] | str, dict[str, Any] | None, dict[str, Any] | None, str]:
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
                raise _CapturedWireError(wire_snapshot, exc) from exc
            return (
                wire_snapshot,
                parsed.parsed_output,
                parsed.usage,
                parsed.provider_model_id or self.provider_model_id,
            )

        if self.fn is None:
            msg = f"Endpoint {self.endpoint_id!r} missing callable fn"
            raise RuntimeError(msg)
        raw_out = await self.fn(record, client)
        if not isinstance(raw_out, (dict, list, str)):
            msg = f"http_endpoint callable {self.endpoint_id!r} returned {type(raw_out).__name__}; expected decoded JSON (dict or list) or str"
            raise TypeError(msg)
        return copy.deepcopy(raw_out), None, None, self.provider_model_id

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
        attempt: int,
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

    async def _run_retry_loop(
        self,
        record: Record,
        manifest: RunManifest,
        active_client: httpx.AsyncClient,
        resolved_headers: dict[str, str],
        policy: BackoffConfig,
        sleeper: Callable[[float], Awaitable[None]],
        *,
        system_block: str,
        prompt_template: str | None,
        criterion: str | None,
        output_schema: dict[str, Any] | None,
    ) -> tuple[
        Literal["ok", "error"],
        int,
        dict[str, Any] | list[Any] | str | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
        str,
        str | None,
        str | None,
    ]:
        raw_response: dict[str, Any] | list[Any] | str | None = None
        parsed_output: dict[str, Any] | None = None
        usage: dict[str, Any] | None = None
        provider_model_id = self.provider_model_id
        error_type: str | None = None
        error_message: str | None = None
        status: Literal["ok", "error"] = "error"
        final_attempt = 1

        for attempt in range(1, policy.max_attempts + 1):
            final_attempt = attempt
            try:
                raw_response, parsed_output, usage, provider_model_id = await self._invoke_once(
                    record,
                    manifest,
                    active_client,
                    resolved_headers,
                    system_block=system_block,
                    prompt_template=prompt_template,
                    criterion=criterion,
                    output_schema=output_schema,
                )
                return "ok", final_attempt, raw_response, parsed_output, usage, provider_model_id, None, None
            except httpx.HTTPStatusError as exc:
                raw_response = _extract_error_raw_response(exc)
                error_type, error_message = type(exc).__name__, str(exc)
                if exc.response.status_code in _RETRYABLE_STATUS_CODES and attempt < policy.max_attempts:
                    await sleeper(_backoff_delay(policy, attempt, _retry_after_seconds(exc.response)))
                    continue
                break
            except httpx.RequestError as exc:
                error_type, error_message = type(exc).__name__, str(exc)
                if attempt < policy.max_attempts:
                    await sleeper(_backoff_delay(policy, attempt))
                    continue
                break
            except _CapturedWireError as exc:
                raw_response = exc.raw_response
                error_type, error_message = type(exc.cause).__name__, str(exc.cause)
                # Tokens were billed even though the output was unusable; keep cost accounting complete.
                raw_usage = raw_response.get("usage") if isinstance(raw_response, dict) else None
                usage = copy.deepcopy(raw_usage) if isinstance(raw_usage, dict) else None
                break
            except Exception as exc:
                error_type, error_message = type(exc).__name__, str(exc)
                break
        if error_message is not None:
            # httpx puts the request URL (and any ${VAR} resolved into it) in its messages; user code may echo headers.
            values, always = self.secret_values()
            error_message = redact(error_message, values, always=always)
        return status, final_attempt, raw_response, parsed_output, usage, provider_model_id, error_type, error_message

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
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> Observation:
        """Execute one observation call with retries, reference guard, and untouched raw_response."""
        assert_no_reference_fields(record, self.reference_fields)
        resolved_headers = self.resolve_runtime_headers()
        policy = self.backoff or BackoffConfig()
        sleeper = sleep_fn or anyio.sleep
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
                status, final_attempt, raw_response, parsed_output, usage, provider_model_id, error_type, error_message = await self._run_retry_loop(
                    record,
                    manifest,
                    active_client,
                    resolved_headers,
                    policy,
                    sleeper,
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
            attempt=final_attempt,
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
