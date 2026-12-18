# SPDX-License-Identifier: GPL-3.0-or-later
"""Flat Pydantic configuration, strict env interpolation, schema export, and corpus loading."""

from __future__ import annotations

import copy
import csv
import errno
import gzip
import io
import json
import os
import re
import stat
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse, urlsplit, urlunsplit

import fsspec
import httpx
import jsonschema
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import JsonValue, SkipJsonSchema

from buttermilk.schemas import Record, find_reference_field_paths, strip_reference_fields

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_ID_URL = "https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json"

_DOLLAR_TOKEN_RE = re.compile(r"\$\{\{.*?\}\}|\$\{([^}]*)\}")
_VALID_ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")


def is_openrouter_url(base_url: str | None) -> bool:
    """Return True if base_url targets OpenRouter."""
    if not base_url:
        return False
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def validate_env_syntax(value: Any) -> None:
    """Reject unsupported ${VAR:-default}, ${{...}}, or invalid env placeholder syntax."""
    if isinstance(value, str):
        for match in _DOLLAR_TOKEN_RE.finditer(value):
            token = match.group(0)
            if token.startswith("${{"):
                msg = f"Unsupported expression syntax {token!r}; only strict ${{ENV_VAR}} placeholders are allowed"
                raise ValueError(msg)
            inner = match.group(1)
            if not _VALID_ENV_NAME_RE.match(inner):
                msg = f"Invalid environment variable placeholder {token!r}; expected ^[A-Z_][A-Z0-9_]*$"
                raise ValueError(msg)
    elif isinstance(value, dict):
        for key, item in value.items():
            validate_env_syntax(key)
            validate_env_syntax(item)
    elif isinstance(value, list):
        for item in value:
            validate_env_syntax(item)


def resolve_env_placeholders(value: Any, *, env: Mapping[str, str] | None = None) -> Any:
    """Strictly substitute ${ENV_VAR} placeholders, failing loudly when unset or empty."""
    environ = env if env is not None else os.environ
    validate_env_syntax(value)
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            resolved = environ.get(var_name, "")
            if not resolved:
                msg = f"Required environment variable {var_name!r} is unset or empty"
                raise ValueError(msg)
            return resolved

        return _DOLLAR_TOKEN_RE.sub(_replace, value)
    if isinstance(value, dict):
        return {k: resolve_env_placeholders(v, env=environ) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env_placeholders(item, env=environ) for item in value]
    return value


def placeholder_values(value: Any, *, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Map each ``${VAR}`` placeholder in ``value`` (recursively) to its current non-empty value, for redaction."""
    environ = env if env is not None else os.environ
    found: dict[str, str] = {}
    if isinstance(value, str):
        for match in _DOLLAR_TOKEN_RE.finditer(value):
            name = match.group(1)
            if name and environ.get(name):
                found["${" + name + "}"] = environ[name]
    elif isinstance(value, dict):
        for key, item in value.items():
            found.update(placeholder_values(key, env=environ))
            found.update(placeholder_values(item, env=environ))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.update(placeholder_values(item, env=environ))
    return found


def redact(text: str, secrets: Mapping[str, str]) -> str:
    """Replace every secret value in ``text`` with its label (e.g. ``${API_KEY}``), longest value first."""
    for label, value in sorted(secrets.items(), key=lambda item: len(item[1]), reverse=True):
        if value:
            text = text.replace(value, label)
    return text


def _describe_template(template: str) -> str:
    """Name a configured value without revealing it: show it only if it is built from ${VAR} placeholders."""
    return f"({template})" if _DOLLAR_TOKEN_RE.search(template) else "(literal value not shown)"


def require_clean_credential(resolved: str, *, template: str, what: str) -> None:
    """Refuse credentials with control characters or surrounding whitespace before they reach an HTTP header.

    A key read from a CRLF ``.env`` file ends in ``\\r``; httpx would reject the header and quote its value in the
    error, which then lands in ``error_message``. The error here names the setting, never the value.
    """
    if resolved != resolved.strip() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in resolved):
        msg = (
            f"{what} {_describe_template(template)} contains a control character or leading/trailing whitespace "
            "(value not shown). Fix the environment variable, e.g. strip CRLF line endings from your .env file."
        )
        raise ValueError(msg)


def normalize_base_url(base_url: str) -> str:
    """Drop trailing slashes from the path so ``.../v1`` and ``.../v1/`` are one endpoint; keep any query string."""
    if "#" in base_url:
        msg = f"base_url {base_url!r} must not contain a '#fragment'; it would never be sent"
        raise ValueError(msg)
    parts = urlsplit(base_url)
    return urlunsplit(parts._replace(path=parts.path.rstrip("/")))


def require_usable_base_url(resolved: str, *, template: str, endpoint_id: str, field: str = "base_url") -> None:
    """Check a resolved base_url or chat_url at setup, naming only the unresolved template in the error."""
    parts = urlsplit(resolved)
    problems = []
    if parts.scheme not in {"http", "https"}:
        problems.append("scheme must be http or https")
    if not parts.hostname:
        problems.append("host is missing")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in resolved):
        problems.append("contains whitespace or control characters")
    if problems:
        msg = f"Endpoint {endpoint_id!r} {field} {template!r} is not usable once resolved: {'; '.join(problems)}"
        raise ValueError(msg)


def chat_completions_url(base_url: str) -> str:
    """Append /chat/completions to the base_url path, keeping its query string after the path."""
    parts = urlsplit(base_url)
    return urlunsplit(parts._replace(path=parts.path.rstrip("/") + "/chat/completions"))


# Request keys buttermilk sets itself; params may not override them.
RESERVED_REQUEST_KEYS = frozenset({"model", "messages", "response_format", "stream"})
_RESERVED_ENUM: list[JsonValue] = [*sorted(RESERVED_REQUEST_KEYS)]


class GenerationParams(BaseModel):
    """Explicit researcher-declared LLM generation parameters.

    Any key beyond the named fields is sent in the request body exactly as written (nested values included), and is
    recorded in the manifest and config_hash. Keys buttermilk sets itself (model, messages, response_format, stream) are
    refused.
    """

    model_config = ConfigDict(extra="allow", json_schema_extra={"propertyNames": {"not": {"enum": _RESERVED_ENUM}}})

    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = None
    # No default: unset means the request carries no effort field and the model's own default applies.
    # Sent as top-level reasoning_effort (OpenAI, Vertex) or as reasoning.effort on OpenRouter.
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None

    @model_validator(mode="after")
    def _refuse_reserved_keys(self) -> GenerationParams:
        extras = self.model_extra or {}
        reserved = sorted(RESERVED_REQUEST_KEYS & set(extras))
        if reserved:
            msg = f"params may not set {reserved}: buttermilk sets these itself"
            raise ValueError(msg)
        if "${" in json.dumps(extras, default=str):
            # Extras are sent and recorded as written, so a resolved secret would land in the manifest in clear.
            msg = "params extra keys may not contain '${...}': they are sent and recorded as written. Use headers for secrets."
            raise ValueError(msg)
        return self

    def request_options(self) -> dict[str, Any]:
        """Exactly what these params put in the request: the named fields that are set, plus every extra key as written."""
        named = {name: getattr(self, name) for name in type(self).model_fields if getattr(self, name) is not None}
        return {**named, **copy.deepcopy(self.model_extra or {})}


class BackoffConfig(BaseModel):
    """How one endpoint's HTTP client waits, retries and times out.

    Waits: a server's Retry-After is obeyed in full, even above max_delay_s. Without one, the wait starts at
    initial_delay_s and doubles with each wait, but no single wait of ours exceeds max_delay_s (5, 10, 20, 40, 60, 60 ...
    s by default; each is jittered down by up to half so parallel workers do not retry in step). 429s are retried for as
    long as the call's total waiting stays within max_wait_s (an hour by default; None means no limit): when the next
    wait would take it past that, the response (a 429, say) or the error is saved at once, never sent early. 408, 5xx,
    529, timeouts and network errors are also limited by max_attempts, which counts the first try (a retried timeout may
    be billed again).

    Time limits: connecting has connect_timeout_s; waiting for the answer has none unless read_timeout_s is set
    (a non-streaming call sends nothing until the generation is finished). TCP keepalive notices a dead connection.
    """

    model_config = ConfigDict(extra="forbid")

    initial_delay_s: float = Field(default=5.0, gt=0.0)
    max_attempts: int = Field(default=6, ge=1)
    max_delay_s: float = Field(default=60.0, gt=0.0)
    max_wait_s: float | None = Field(default=3600.0, gt=0.0)
    connect_timeout_s: float = Field(default=30.0, gt=0.0)
    read_timeout_s: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def _explain_replaced_settings(cls, data: Any) -> Any:
        replaced = {
            "timeout_s": "was replaced by connect_timeout_s (connecting) and read_timeout_s (waiting for the answer; no limit by default)",
        }
        if isinstance(data, dict) and (old := [key for key in replaced if key in data]):
            msg = "; ".join(f"backoff.{key} {replaced[key]}" for key in old)
            raise ValueError(msg)
        return data


class OpenRouterProviderConfig(BaseModel):
    """OpenRouter provider/ZDR routing policy."""

    model_config = ConfigDict(extra="forbid")

    order: list[str] | None = None
    only: list[str] | None = None
    ignore: list[str] | None = None
    allow_fallbacks: bool | None = None
    require_parameters: bool | None = None
    data_collection: Literal["allow", "deny"] | None = None
    zdr: bool | None = None
    sort: Literal["price", "throughput", "latency"] | None = None


class CorpusConfig(BaseModel):
    """Corpus input specification."""

    model_config = ConfigDict(extra="forbid")

    uri: str = Field(min_length=1)
    id_field: str = "record_id"
    content_field: str = "content"
    metadata_fields: list[str] | None = None


class SinkConfig(BaseModel):
    """Append-only fsspec observation sink specification."""

    model_config = ConfigDict(extra="forbid")

    uri: str = Field(min_length=1)
    endpoint_url: str | None = None
    storage_options: dict[str, Any] = Field(default_factory=dict)  # fsspec options: any JSON value, e.g. anon: true, client_kwargs: {...}


class LLMEndpoint(BaseModel):
    """OpenAI-compatible LLM endpoint definition (OpenRouter default)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    id: str = Field(min_length=1)
    kind: Literal["llm"] = "llm"
    model: str = Field(min_length=1)
    base_url: str = OPENROUTER_BASE_URL
    # Full chat-completions URL for servers that speak OpenAI chat JSON at a non-standard path (e.g. a Vertex
    # rawPredict URL). Used verbatim instead of {base_url}/chat/completions; mutually exclusive with base_url.
    chat_url: str | None = None
    api_key: str | None = None
    # How the Authorization header is supplied when not by api_key: "google" = the machine's Google application-default
    # login, renewed as needed for every try (needs the [google] extra). From Python, any httpx.Auth object.
    auth: Literal["google"] | SkipJsonSchema[httpx.Auth] | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    params: GenerationParams | None = None
    provider: OpenRouterProviderConfig | None = None
    prompts: list[str] | None = None
    criteria: list[str] | None = None
    system_prompt: str | None = None
    output_schema: str | dict[str, Any] | None = None
    repeats: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1)
    backoff: BackoffConfig | None = None

    @model_validator(mode="after")
    def _validate_openrouter_provider_and_env(self) -> LLMEndpoint:
        if self.chat_url is not None:
            # base_url always has a value (the OpenRouter default), so "set" means "not the default".
            if self.base_url != OPENROUTER_BASE_URL:
                msg = f"Endpoint {self.id!r}: chat_url and base_url are mutually exclusive; set one"
                raise ValueError(msg)
            if "#" in self.chat_url:
                msg = f"Endpoint {self.id!r} chat_url {self.chat_url!r} must not contain a '#fragment'"
                raise ValueError(msg)
        if self.provider is not None and not is_openrouter_url(self.target_url_template):
            msg = f"Endpoint {self.id!r} sets OpenRouter 'provider' on non-OpenRouter URL {self.target_url_template!r}"
            raise ValueError(msg)
        if self.auth is not None and (self.api_key is not None or any(key.lower() == "authorization" for key in self.headers)):
            msg = f"Endpoint {self.id!r}: auth supplies the Authorization header; do not also set api_key or an Authorization header"
            raise ValueError(msg)
        validate_env_syntax(self.base_url)
        validate_env_syntax(self.chat_url)
        validate_env_syntax(self.api_key)
        validate_env_syntax(self.headers)
        return self

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        return normalize_base_url(value)

    @property
    def target_url_template(self) -> str:
        """The configured URL requests go to: chat_url if set, else base_url (unresolved ${VAR} templates)."""
        return self.chat_url if self.chat_url is not None else self.base_url


class CollectConfig(BaseModel):
    """Top-level flat buttermilk.yaml schema."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0.0"] = "2.0.0"
    corpus: str | CorpusConfig
    sink: str | SinkConfig
    reference_fields: list[str] = Field(default_factory=list)
    system_prompt: str | None = None
    prompts: list[str] = Field(default_factory=list)
    criteria: list[str] = Field(default_factory=list)
    output_schema: str | dict[str, Any] | None = None
    params: GenerationParams | None = None
    provider: OpenRouterProviderConfig | None = None
    repeats: int = Field(default=1, ge=1)
    concurrency: int = Field(default=10, ge=1)
    backoff: BackoffConfig = Field(default_factory=BackoffConfig)
    endpoints: list[LLMEndpoint] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> CollectConfig:
        seen_ids: set[str] = set()
        for ep in self.endpoints:
            if ep.id in seen_ids:
                msg = f"Duplicate endpoint id {ep.id!r} in CollectConfig.endpoints"
                raise ValueError(msg)
            seen_ids.add(ep.id)
            if ep.params is None and self.params is None:
                msg = f"Endpoint {ep.id!r} is missing explicit GenerationParams ('params')"
                raise ValueError(msg)
        id_field = self.corpus.id_field if isinstance(self.corpus, CorpusConfig) else "record_id"
        if id_field in self.reference_fields:
            msg = (
                f"id_field {id_field!r} cannot also be listed in reference_fields: the record id is sent to every "
                "endpoint (e.g. via {{ record_id }}) and written to every output, so it cannot hold a hidden label"
            )
            raise ValueError(msg)
        validate_env_syntax(self.corpus.model_dump() if isinstance(self.corpus, CorpusConfig) else self.corpus)
        validate_env_syntax(self.sink.model_dump() if isinstance(self.sink, SinkConfig) else self.sink)
        return self


def resolve_endpoint_api_key(endpoint: LLMEndpoint, *, env: Mapping[str, str] | None = None) -> str | None:
    """Resolve ephemeral API key in memory without disk caching."""
    environ = env if env is not None else os.environ
    if endpoint.api_key is not None:
        resolved = str(resolve_env_placeholders(endpoint.api_key, env=environ))
        if not resolved:
            msg = f"Resolved empty api_key for endpoint {endpoint.id!r}"
            raise ValueError(msg)
        require_clean_credential(resolved, template=endpoint.api_key, what=f"api_key of endpoint {endpoint.id!r}")
        return resolved

    header_keys = {k.lower() for k in endpoint.headers}
    if "authorization" in header_keys:
        return None

    if is_openrouter_url(str(resolve_env_placeholders(endpoint.target_url_template, env=environ))):
        token = environ.get("OPENROUTER_API_KEY", "")
        if not token:
            msg = f"OpenRouter endpoint {endpoint.id!r} requires OPENROUTER_API_KEY in environment"
            raise ValueError(msg)
        require_clean_credential(token, template="${OPENROUTER_API_KEY}", what=f"api_key of endpoint {endpoint.id!r}")
        return token
    return None


# Endpoint fields that can carry a secret. They stay as ``${VAR}`` templates everywhere a config is held or recorded and
# are resolved only in memory when a request is built, so a token never reaches the manifest or config_hash.
ENDPOINT_SECRET_FIELDS = ("base_url", "chat_url", "api_key", "headers")
# Methodological text (prompts, criteria, system prompt, output schema) is the researcher's wording and is never
# env-substituted, at the top level or on an endpoint: a literal ``${...}`` in a prompt stays as written.
METHOD_TEXT_FIELDS = ("prompts", "criteria", "system_prompt", "output_schema")


def resolve_config_env(config: CollectConfig, *, env: Mapping[str, str] | None = None) -> CollectConfig:
    """Return a copy of CollectConfig with ${ENV_VAR} placeholders resolved in memory, except endpoint secret fields and prompt text.

    The secret fields (``ENDPOINT_SECRET_FIELDS``) are checked to resolve now, so an unset variable fails early, but the
    template is what is kept. A loaded config run through ``collect`` then records the same endpoint identity and
    config_hash as the same YAML run from the CLI, and no resolved secret is persisted.
    """
    environ = env if env is not None else os.environ
    raw = config.model_dump(mode="python")
    top_kept = {k: raw.pop(k) for k in METHOD_TEXT_FIELDS if k in raw}
    ep_kept = [{k: ep.pop(k) for k in (*ENDPOINT_SECRET_FIELDS, *METHOD_TEXT_FIELDS) if k in ep} for ep in raw["endpoints"]]
    # Fail now on a bad or unset secret variable, but keep only the template: the resolved value is discarded.
    resolve_env_placeholders([{k: v for k, v in kept.items() if k in ENDPOINT_SECRET_FIELDS} for kept in ep_kept], env=environ)
    resolved = resolve_env_placeholders(raw, env=environ)
    resolved.update(top_kept)
    for ep, kept in zip(resolved["endpoints"], ep_kept, strict=True):
        ep.update(kept)
    return CollectConfig.model_validate(resolved)


def load_raw_config(path: str | Path) -> dict[str, Any]:
    """Read raw YAML mapping from path and verify top-level mapping structure."""
    cfg_path = Path(path)
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        msg = f"Configuration file {cfg_path} must contain a YAML mapping"
        raise ValueError(msg)
    return loaded


def load_config(path: str | Path, *, resolve_env: bool = True, env: Mapping[str, str] | None = None) -> CollectConfig:
    """Load, validate, and optionally resolve ${ENV_VAR} placeholders in buttermilk.yaml."""
    raw = load_raw_config(path)
    cfg = CollectConfig.model_validate(raw)
    if resolve_env:
        return resolve_config_env(cfg, env=env)
    return cfg


def export_config_schema(output_path: str | Path | None = None) -> dict[str, Any]:
    """Export Draft 2020-12 JSON Schema for CollectConfig with injected $schema and $id."""
    schema = CollectConfig.model_json_schema()
    schema["$schema"] = JSON_SCHEMA_DIALECT
    schema["$id"] = SCHEMA_ID_URL
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema


_PROMPT_FILE_SUFFIXES = frozenset({".md", ".txt", ".j2", ".jinja", ".jinja2", ".prompt", ".json", ".yaml", ".yml"})


# A value containing any of these is always literal text and is never stat()ed: multi-line text is a prompt, and
# no filesystem accepts NUL in a name.
_NEVER_IN_A_PATH = ("\n", "\r", "\x00")
# stat() errnos meaning "the OS rejects this name", not "this file is unreadable": the value cannot name a file.
_NAME_REJECTED_ERRNOS = frozenset({errno.ENAMETOOLONG, errno.EINVAL})


def _looks_like_file_reference(value: str) -> bool:
    """True if a value that names no existing file must have been meant as one, so it fails instead of being sent.

    Only whitespace-free, non-template strings qualify, and only when they contain a path separator or end in a
    prompt-file suffix: ``prompts/judge`` and ``judge.md`` are path typos, while ``Use the codebook in codebook.md``
    and the bare criterion ``clarity`` are literal text.
    """
    if any(ch.isspace() or ch == "\x00" for ch in value) or "{{" in value or "{%" in value:
        return False
    return "/" in value or "\\" in value or Path(value).suffix.lower() in _PROMPT_FILE_SUFFIXES


def _regular_file_status(candidate: Path) -> tuple[bool, str | None]:
    """Return (is_regular_file, os_rejection_reason) without pathlib's version-dependent error swallowing.

    Absent paths are (False, None); names the OS rejects outright (too long, invalid) are (False, reason).
    Every other OSError, e.g. PermissionError on a real prompt directory, propagates.
    """
    try:
        st = candidate.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False, None
    except OSError as exc:
        if exc.errno in _NAME_REJECTED_ERRNOS:
            return False, exc.strerror or errno.errorcode.get(exc.errno or 0, "rejected")
        raise
    return stat.S_ISREG(st.st_mode), None


def _resolve_existing_file(value: str, base_dir: Path | None) -> Path | None:
    if any(ch in value for ch in _NEVER_IN_A_PATH):
        return None
    candidate = Path(value)
    searched = [base_dir / candidate] if not candidate.is_absolute() and base_dir is not None else []
    searched.append(candidate)
    rejection: str | None = None
    for path in searched:
        is_file, reason = _regular_file_status(path)
        if is_file:
            return path
        rejection = rejection or reason
    if _looks_like_file_reference(value):
        where = f" (looked in {base_dir} and the working directory)" if base_dir is not None else ""
        why = f" The OS rejected the name: {rejection}." if rejection else ""
        msg = f"Prompt/criterion file not found: {value!r}{where}.{why} Refusing to send the path itself as prompt text."
        raise FileNotFoundError(msg)
    return None


def resolve_text_or_path(value: str | Path | None, *, base_dir: Path | None = None) -> str | None:
    """Load UTF-8 text from an existing file path, or return literal string; a missing *.md/*.j2/... path raises."""
    if value is None:
        return None
    if isinstance(value, Path):
        return value.read_text(encoding="utf-8")
    target = _resolve_existing_file(value, base_dir)
    return target.read_text(encoding="utf-8") if target is not None else value


def resolve_criterion(entry: str, *, base_dir: Path | None = None) -> tuple[str, str]:
    """Return (criterion_label, criterion_rubric_text) for a criterion string or file path."""
    target = _resolve_existing_file(entry, base_dir)
    if target is not None:
        return target.stem, target.read_text(encoding="utf-8")
    return entry, entry


def resolve_output_schema(value: str | Path | dict[str, Any] | None, *, base_dir: Path | None = None) -> dict[str, Any] | None:
    """Load an output JSON schema dict from a mapping or JSON file path."""
    if value is None:
        return None
    if isinstance(value, dict):
        return _checked_schema(value)
    candidate = Path(value)
    if not candidate.is_absolute() and base_dir is not None and _regular_file_status(base_dir / candidate)[0]:
        candidate = base_dir / candidate
    is_file, rejection = _regular_file_status(candidate)
    if not is_file:
        why = f" (the OS rejected the name: {rejection})" if rejection else ""
        msg = f"Output schema path not found: {value!r}{why}"
        raise FileNotFoundError(msg)
    loaded = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        msg = f"Output schema in {candidate} must be a JSON object"
        raise ValueError(msg)
    return _checked_schema(loaded)


def _checked_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Fail at setup (dry runs included) on a schema that is not valid JSON Schema, before any call is billed."""
    jsonschema.validators.validator_for(schema).check_schema(schema)
    return schema


def assemble_system_block(
    system_prompt: str | None,
    criterion_rubric: str | None,
    output_schema: dict[str, Any] | None,
) -> str:
    """Assemble deterministic leading static system block [system_prompt, criterion_rubric, output_schema]."""
    sections: list[str] = []
    if system_prompt:
        sections.append(system_prompt.strip())
    if criterion_rubric:
        sections.append(f"## Active Criterion\n\n{criterion_rubric.strip()}")
    if output_schema is not None:
        schema_json = json.dumps(output_schema, sort_keys=True, indent=2)
        sections.append(f"## Output JSON Schema\n\n```json\n{schema_json}\n```")
    return "\n\n".join(sections)


def _read_raw_rows_from_uri(uri: str) -> list[dict[str, Any]]:
    lower = uri.lower()
    with fsspec.open(uri, "rb") as raw_stream:
        data = raw_stream.read()
    if lower.endswith(".gz"):
        text = gzip.decompress(data).decode("utf-8")
        inner_lower = lower[:-3]
    else:
        text = data.decode("utf-8")
        inner_lower = lower

    if inner_lower.endswith(".jsonl"):
        # Split on "\n" only: splitlines() also splits on U+2028, U+0085 etc., which JSON leaves unescaped inside strings.
        return [json.loads(line) for line in text.split("\n") if line.strip()]
    if inner_lower.endswith(".json"):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            msg = f"JSON corpus {uri!r} must contain a list of records"
            raise ValueError(msg)
        return parsed
    if inner_lower.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        return list(reader)
    msg = f"Unsupported corpus file extension for {uri!r}; expected .jsonl, .jsonl.gz, .json, or .csv"
    raise ValueError(msg)


def require_unique_record_ids(records: Sequence[Record], *, source: str) -> None:
    """Fail loudly on duplicate record ids, which would make observations ambiguous to attribute."""
    counts = Counter(rec.record_id for rec in records)
    duplicates = sorted(rid for rid, n in counts.items() if n > 1)
    if duplicates:
        msg = f"Duplicate record_id values in {source} ({len(duplicates)} ids, e.g. {duplicates[:10]}); observations would be ambiguous to attribute"
        raise ValueError(msg)


def _require_reference_fields_present(raw_rows: list[dict[str, Any]], reference_fields: Sequence[str], *, uri: str) -> None:
    """Fail loudly when a declared reference field occurs nowhere in the corpus.

    Stripping matches key names exactly (at any depth). A typo ("groundtruth") or a dotted path
    ("annotations.gold") would otherwise strip nothing and silently send the labels to the model.
    """
    if not reference_fields or not raw_rows:
        return
    found: set[str] = set()
    for row in raw_rows:
        found |= find_reference_field_paths(row, reference_fields)
        if len(found) == len(set(reference_fields)):
            return
    missing = sorted(set(reference_fields) - found)
    msg = (
        f"reference_fields {missing} do not occur as a key anywhere in corpus {uri!r}; "
        "names must match corpus keys exactly (nested keys are matched by name, not by dotted path). "
        "Refusing to run because a misspelt reference field would leak the labels it was meant to hide."
    )
    raise ValueError(msg)


def load_records(
    source: str | Path | CorpusConfig,
    *,
    id_field: str = "record_id",
    content_field: str = "content",
    reference_fields: Sequence[str] = (),
    metadata_fields: Sequence[str] | None = None,
    limit: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    require_unique_ids: bool = True,
) -> list[Record]:
    """Load corpus items via fsspec, stripping configured reference_fields and slicing shards.

    Duplicate record ids fail loudly (checked across the whole corpus, before sharding) unless
    require_unique_ids=False.
    """
    if shard_count < 1:
        msg = f"shard_count must be >= 1, got {shard_count}"
        raise ValueError(msg)
    if shard_index < 0 or shard_index >= shard_count:
        msg = f"shard_index must be in [0, {shard_count}), got {shard_index}"
        raise ValueError(msg)

    if isinstance(source, CorpusConfig):
        uri = source.uri
        resolved_id_field = source.id_field
        resolved_content_field = source.content_field
        resolved_metadata_fields: Sequence[str] | None = source.metadata_fields
    else:
        uri = str(source)
        resolved_id_field = id_field
        resolved_content_field = content_field
        resolved_metadata_fields = metadata_fields

    raw_rows = _read_raw_rows_from_uri(uri)
    _require_reference_fields_present(raw_rows, reference_fields, uri=uri)
    records = [
        strip_reference_fields(
            row,
            reference_fields=reference_fields,
            id_field=resolved_id_field,
            content_field=resolved_content_field,
            metadata_fields=resolved_metadata_fields,
            source_uri=uri,
        )
        for row in raw_rows
    ]
    if require_unique_ids:
        require_unique_record_ids(records, source=uri)
    if shard_count > 1:
        records = [rec for idx, rec in enumerate(records) if idx % shard_count == shard_index]
    if limit is not None:
        if limit < 0:
            msg = f"limit must be >= 0, got {limit}"
            raise ValueError(msg)
        records = records[:limit]
    return records
