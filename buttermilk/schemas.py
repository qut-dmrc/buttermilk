# SPDX-License-Identifier: GPL-3.0-or-later
"""Canonical v2.0 schemas for records, run manifests, and observations."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from buttermilk.cost import Cost, EndpointPrices, PriceData

SCHEMA_VERSION = "2.2.0"
SUPPORTED_MAJOR_VERSION = 2
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ObservationKey = tuple[str, str, str, str, str, int]


def sha256_canonical(payload: Any) -> str:
    """Return a deterministic lowercase hex SHA-256 digest for any JSON-serializable payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_request_hash(
    resolved_system_block: str | None,
    prompt_template: str | None,
    criterion: str | None,
    output_schema: dict[str, Any] | None,
) -> str:
    """Hash the unrendered static prompt/criterion/schema tuple for 1:1 manifest join."""
    return sha256_canonical(
        {
            "resolved_system_block": resolved_system_block,
            "prompt_template": prompt_template,
            "criterion": criterion,
            "output_schema": output_schema,
        }
    )


def _validate_semver_major(value: str) -> str:
    if not _SEMVER_RE.match(value):
        msg = f"Invalid SemVer schema_version: {value!r}"
        raise ValueError(msg)
    major = int(value.split(".", maxsplit=1)[0])
    if major != SUPPORTED_MAJOR_VERSION:
        msg = f"Incompatible schema_version major {major}; expected {SUPPORTED_MAJOR_VERSION}.x"
        raise ValueError(msg)
    return value


class ContentPart(BaseModel):
    """Typed multimodal input segment inside a Record."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["text", "image_ref", "chunk_offset"]
    text: str | None = None
    uri: str | None = None
    mime_type: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_part_payload(self) -> ContentPart:
        if self.type == "text" and self.text is None:
            msg = "ContentPart with type='text' requires 'text'"
            raise ValueError(msg)
        if self.type == "image_ref" and not self.uri:
            msg = "ContentPart with type='image_ref' requires 'uri'"
            raise ValueError(msg)
        if self.type == "chunk_offset" and (self.start_offset is None or self.end_offset is None):
            msg = "ContentPart with type='chunk_offset' requires 'start_offset' and 'end_offset'"
            raise ValueError(msg)
        return self


class RecordHashEntry(BaseModel):
    """Per-part SHA-256 digest of a stripped corpus stimulus."""

    model_config = ConfigDict(extra="forbid")

    part_id: str = Field(min_length=1)
    content_type: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)


class Record(BaseModel):
    """Immutable corpus item with configured reference_fields stripped before execution."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(min_length=1)
    record_hash: str = ""
    part_hashes: list[RecordHashEntry] = Field(default_factory=list)
    content: str | list[ContentPart]
    source_uri: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    reference_excluded: bool = True

    @field_validator("reference_excluded")
    @classmethod
    def _require_reference_excluded(cls, value: bool) -> bool:
        if not value:
            msg = "Record.reference_excluded must be True"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _populate_hashes(self) -> Record:
        if isinstance(self.content, list) and not self.content:
            msg = "Record.content list must not be empty"
            raise ValueError(msg)
        if not self.part_hashes:
            if isinstance(self.content, str):
                self.part_hashes = [
                    RecordHashEntry(
                        part_id="content",
                        content_type="text",
                        sha256=hashlib.sha256(self.content.encode("utf-8")).hexdigest(),
                    )
                ]
            else:
                self.part_hashes = [
                    RecordHashEntry(
                        part_id=f"part_{idx}",
                        content_type=part.type,
                        sha256=sha256_canonical(part.model_dump(mode="json")),
                    )
                    for idx, part in enumerate(self.content)
                ]
        if not self.record_hash:
            serialized_content = self.content if isinstance(self.content, str) else [part.model_dump(mode="json") for part in self.content]
            self.record_hash = sha256_canonical(
                {
                    "record_id": self.record_id,
                    "content": serialized_content,
                    "metadata": self.metadata,
                }
            )
        elif not _HEX64_RE.match(self.record_hash):
            msg = f"Invalid Record.record_hash hex digest: {self.record_hash!r}"
            raise ValueError(msg)
        return self


def _find_forbidden_keys(payload: Any, forbidden: set[str], prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key in forbidden:
                found.append(path)
            found.extend(_find_forbidden_keys(value, forbidden, path))
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            found.extend(_find_forbidden_keys(item, forbidden, f"{prefix}[{idx}]"))
    return found


def assert_no_reference_fields(record: Record, reference_fields: Sequence[str]) -> None:
    """Fail loudly if any configured reference field appears anywhere inside a Record."""
    if not reference_fields:
        return
    if not record.reference_excluded:
        msg = f"Record {record.record_id!r} failed reference_excluded invariant"
        raise ValueError(msg)
    forbidden = set(reference_fields)
    leaks = _find_forbidden_keys(record.metadata, forbidden, "metadata")
    if isinstance(record.content, list):
        for idx, part in enumerate(record.content):
            leaks.extend(_find_forbidden_keys(part.metadata, forbidden, f"content[{idx}].metadata"))
    if leaks:
        msg = f"Forbidden reference_fields leaked into Record {record.record_id!r}: {', '.join(leaks)}"
        raise ValueError(msg)


def _strip_nested(payload: Any, forbidden: set[str]) -> Any:
    if isinstance(payload, dict):
        return {k: _strip_nested(v, forbidden) for k, v in payload.items() if k not in forbidden}
    if isinstance(payload, list):
        return [_strip_nested(item, forbidden) for item in payload]
    return payload


def find_reference_field_paths(raw: Any, reference_fields: Sequence[str]) -> set[str]:
    """Return the configured reference field names that occur as a key anywhere inside raw."""
    forbidden = set(reference_fields)
    found: set[str] = set()
    stack: list[Any] = [raw]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            found.update(key for key in item if key in forbidden)
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def strip_reference_fields(
    raw: dict[str, Any],
    reference_fields: Sequence[str],
    *,
    id_field: str = "record_id",
    content_field: str = "content",
    metadata_fields: Sequence[str] | None = None,
    source_uri: str | None = None,
) -> Record:
    """Build a stripped Record from a raw corpus row, removing configured reference_fields."""
    if id_field not in raw or not str(raw[id_field]).strip():
        msg = f"Missing or empty corpus id_field {id_field!r}"
        raise ValueError(msg)
    if content_field not in raw or raw[content_field] is None:
        msg = f"Missing corpus content_field {content_field!r}"
        raise ValueError(msg)

    forbidden = set(reference_fields)
    if id_field in forbidden:
        msg = f"id_field {id_field!r} cannot also be listed in reference_fields: the record id is sent to every endpoint and written to every output"
        raise ValueError(msg)
    if content_field in forbidden:
        msg = f"content_field {content_field!r} cannot also be listed in reference_fields"
        raise ValueError(msg)

    raw_content = raw[content_field]
    content: str | list[ContentPart]
    if isinstance(raw_content, dict):
        # str(dict) would send every nested key verbatim, reference fields included.
        msg = f"Corpus content_field {content_field!r} must be a string or a list of content parts, got an object; flatten it in corpus preparation"
        raise ValueError(msg)
    if isinstance(raw_content, list):
        content = [ContentPart.model_validate(_strip_nested(part, forbidden)) for part in raw_content]
    else:
        content = str(raw_content)

    excluded = {id_field, content_field, *forbidden}
    if metadata_fields is None:
        metadata = {k: _strip_nested(v, forbidden) for k, v in raw.items() if k not in excluded}
    else:
        allowed = [field for field in metadata_fields if field not in excluded]
        metadata = {k: _strip_nested(raw[k], forbidden) for k in allowed if k in raw}

    return Record(
        record_id=str(raw[id_field]),
        content=content,
        source_uri=source_uri,
        metadata=metadata,
        reference_excluded=True,
    )


class ObservationRecordRef(BaseModel):
    """Reference entry linking an Observation back to stripped stimulus record(s)."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(min_length=1)
    record_hash: str = Field(min_length=1)
    role: str = Field(default="primary", min_length=1)


class ContentFilterSettingSent(BaseModel):
    """A content-filter setting sent with every request to an endpoint, exactly as sent, and who set it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["buttermilk_default", "params"]
    setting: dict[str, Any]


class ResolvedEndpoint(BaseModel):
    """Sanitized endpoint specification captured in RunManifest (no secrets)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint_kind: Literal["llm", "cots", "rest"]
    adapter: str = Field(min_length=1)
    base_url: str | None = None
    chat_url: str | None = None
    model_or_path: str = Field(min_length=1)
    openrouter_provider: dict[str, Any] | None = None
    explicit_generation_params: dict[str, Any] | None = None
    reference_fields: list[str] = Field(default_factory=list)
    operational_policy: dict[str, Any] = Field(default_factory=dict)
    # The content-filter setting sent with each request and who set it: {"source": "buttermilk_default" | "params",
    # "setting": <exact keys and values sent>}. None means buttermilk sent no setting it recognises (other params are
    # sent as written and not interpreted), or the manifest predates this field. None never means "filters off".
    content_filter_setting_sent: ContentFilterSettingSent | None = None
    config_hash: str = Field(min_length=1)
    # Not part of config_hash: updated prices must never block resume. None when the price library has no price.
    prices: EndpointPrices | None = None


class ProvenanceSnapshot(BaseModel):
    """Unrendered static prompt, criterion, and output schema provenance entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_id: str | None = None
    criterion: str | None = None
    resolved_system_block_hash: str | None = None
    prompt_template_hash: str | None = None
    output_schema_hash: str | None = None


class ExecutionEnvMetadata(BaseModel):
    """Runtime environment metadata recorded on RunManifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    runner_type: Literal["local", "cloud_run_job", "hf_job", "prefect_push"] = "local"
    concurrency: int = Field(ge=1)
    backoff: dict[str, Any]
    python_version: str
    os_platform: str
    cli_flags: dict[str, Any] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """Immutable execution header persisted before observation runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    manifest_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    created_at: datetime
    buttermilk_version: str
    study_git_sha: str
    uv_lock_hash: str
    endpoints: dict[str, ResolvedEndpoint]
    request_provenance: dict[str, ProvenanceSnapshot] = Field(default_factory=dict)
    execution_env: ExecutionEnvMetadata
    prices: PriceData | None = None

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        return _validate_semver_major(value)

    @field_validator("created_at")
    @classmethod
    def _require_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            msg = "RunManifest.created_at must be timezone-aware"
            raise ValueError(msg)
        return value


# Where a call failed, which is always known; never read from message text. See classify_error in wrapper.py.
ErrorClass = Literal["connection", "http", "provider", "refusal", "invalid_output", "invalid_response", "other"]


class SentRequest(BaseModel):
    """One HTTP request as sent: method, URL without its query string, and the exact body (no headers)."""

    model_config = ConfigDict(extra="forbid")

    method: str
    url: str
    body: dict[str, Any] | list[Any] | str | None = None  # JSON as decoded from the bytes sent; other text as is


class FailedAttempt(BaseModel):
    """One try that failed (an error status or no response), in the order made, including the last if it failed."""

    model_config = ConfigDict(extra="forbid")

    request: int = Field(ge=0)  # index into Observation.requests
    started_at: datetime
    http_status: int | None = None
    response_headers: dict[str, str] | None = None  # as received, except Set-Cookie
    body: dict[str, Any] | list[Any] | str | None = None  # the response body as received
    error_type: str | None = None  # the exception's name when no response arrived
    error_message: str | None = None
    wait_s: float | None = None  # the wait before the next try; None when none followed


class Observation(BaseModel):
    """Append-only JSONL observation envelope preserving untouched wire raw_response."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    observation_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    manifest_id: str = Field(min_length=1)
    record_id: str = Field(min_length=1)
    record_hash: str = Field(min_length=1)
    record_hashes: list[ObservationRecordRef] = Field(min_length=1)
    endpoint_id: str = Field(min_length=1)
    endpoint_kind: Literal["llm", "cots", "rest"]
    model_alias: str = Field(min_length=1)
    provider_model_id: str = Field(min_length=1)
    prompt_id: str | None = None
    criterion: str | None = None
    request_hash: str | None = None
    repeat_idx: int = Field(ge=0)
    # HTTP tries made for an LLM call; None for http_endpoint callables, which may send several requests.
    attempt: int | None = Field(default=None, ge=1)
    status: Literal["ok", "error"]
    raw_response: dict[str, Any] | list[Any] | str | None = None
    parsed_output: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    error_class: ErrorClass | None = None  # absent on rows written before it existed
    # LLM rows only (None on http_endpoint rows and rows written before 2.1.0); usage above stays verbatim.
    tokens: dict[str, Any] | None = None
    cost: Cost | None = None
    error_type: str | None = None
    error_message: str | None = None
    http_status: int | None = None
    # Every response header as received, except Set-Cookie; None when no response arrived, on rows written before
    # it existed, and for http_endpoint successes (the callable returns decoded data, not the response).
    response_headers: dict[str, str] | None = None
    # Every request sent and every try that failed, so an error a retry recovered from stays on record (2.2.0).
    requests: list[SentRequest] | None = None
    failed_attempts: list[FailedAttempt] | None = None
    latency_ms: int = Field(ge=0)
    observed_at: datetime

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        return _validate_semver_major(value)

    @field_validator("observed_at")
    @classmethod
    def _require_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            msg = "Observation.observed_at must be timezone-aware"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_consistency(self) -> Observation:
        if self.status == "ok":
            if self.raw_response is None:
                msg = "Observation with status='ok' requires non-None raw_response"
                raise ValueError(msg)
            if any(v is not None for v in (self.error_class, self.error_type, self.error_message, self.http_status)):
                msg = "Observation with status='ok' must not set error_class, error_type, error_message or http_status"
                raise ValueError(msg)
        else:
            # A provider error without a code of its own has error_class but no error_type.
            if not self.error_type and self.error_class is None:
                msg = "Observation with status='error' requires error_class or a non-empty error_type"
                raise ValueError(msg)
            if self.error_message is None:
                msg = "Observation with status='error' requires error_message"
                raise ValueError(msg)

        if self.endpoint_kind in ("cots", "rest") and (self.prompt_id is not None or self.criterion is not None or self.request_hash is not None):
            msg = f"Observation with endpoint_kind={self.endpoint_kind!r} must keep prompt_id, criterion, and request_hash as None"
            raise ValueError(msg)
        return self

    @property
    def is_done(self) -> bool:
        """True for a cell a resume must not ask again: we got the model's answer (ok, refusal, or unusable output).

        Re-asking only those that failed to parse would select which answers are kept, so only failures that did not
        reach the model's answer (connection, http, provider, invalid_response, other) are retried.
        """
        return self.status == "ok" or self.error_class in ("refusal", "invalid_output")

    @property
    def backfill_key(self) -> ObservationKey:
        """Return NULL-safe anti-join tuple for targeted backfills."""
        return (
            self.record_id,
            self.record_hash,
            self.endpoint_id,
            self.request_hash or "",
            self.model_alias,
            self.repeat_idx,
        )
