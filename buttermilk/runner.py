# SPDX-License-Identifier: GPL-3.0-or-later
"""Stateless async/streaming buttermilk.collect(...) runner with dry-run, smoke, and backfill."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import platform
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import anyio
import httpx
import pydantic_core
from genai_prices.data_snapshot import DataSnapshot
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from buttermilk.adapters.openai import OpenAIAdapter, with_default_safety_settings
from buttermilk.auth import GoogleAuth, auth_method, resolve_auth
from buttermilk.config import (
    ENDPOINT_SECRET_FIELDS,
    METHOD_TEXT_FIELDS,
    BackoffConfig,
    CollectConfig,
    CorpusConfig,
    GenerationParams,
    LLMEndpoint,
    OpenRouterProviderConfig,
    SinkConfig,
    assemble_system_block,
    is_openrouter_url,
    load_raw_config,
    load_records,
    placeholder_values,
    require_unique_record_ids,
    require_usable_base_url,
    resolve_criterion,
    resolve_endpoint_api_key,
    resolve_env_placeholders,
    resolve_output_schema,
    resolve_text_or_path,
    validate_env_syntax,
)
from buttermilk.cost import load_price_data, resolve_pricing
from buttermilk.schemas import (
    SCHEMA_VERSION,
    ContentFilterSettingSent,
    ExecutionEnvMetadata,
    Observation,
    ObservationKey,
    ProvenanceSnapshot,
    Record,
    ResolvedEndpoint,
    RunManifest,
    assert_no_reference_fields,
    compute_request_hash,
    sha256_canonical,
)
from buttermilk.sink import ObservationSink
from buttermilk.telemetry import configure_otel_if_enabled, get_logger
from buttermilk.wrapper import ObservableWrapper, build_http_client

# Flush completed observations to a new immutable part file at least this often, bounding loss on a hard kill.
FLUSH_MAX_OBSERVATIONS = 500
FLUSH_MAX_AGE_S = 2.0
# How long sink writes may keep failing before the run stops loudly. Shorter outages are ridden out: rows stay in
# memory and each failed batch is retried under its own part name (s3fs and gcsfs also retry each request themselves).
SINK_OUTAGE_LIMIT_S = 15 * 60.0


class CollectResult(BaseModel):
    """Immutable run summary with helper to stream observations from sink."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest: RunManifest
    sink_uri: str
    observation_uris: list[str] = Field(default_factory=list)
    observations_written: int = 0
    skipped_backfill: int = 0
    ok_count: int = 0
    # Refused or content-filtered cells: status="error" but done (Observation.is_done), so not in error_count.
    refusal_count: int = 0
    # Answers that are truncated, not JSON, or fail the output schema: also done, so not in error_count.
    invalid_output_count: int = 0
    error_count: int = 0
    dry_run: bool = False
    pending_count: int = 0
    # Sum of known LLM costs in this run (reported or calculated; not an invoice), and LLM rows whose cost is unknown.
    # None when some rows' costs are unknown and none is known: the total is unknown, not 0.
    cost_usd: Decimal | None = Decimal(0)
    cost_unknown: int = 0
    _sink: ObservationSink | None = PrivateAttr(default=None)

    def read_observations(self, all_existing: bool = False) -> list[Observation]:
        """Return the done observations (Observation.is_done: ok, refusal and invalid_output rows) from this run or the full sink.

        Refusals and unusable output are data: the model's answer to the request. Filter on ``status == "ok"`` for
        parsed answers only.
        """
        if self._sink is None:
            return []
        rows = self._sink.read_observations_sync() if all_existing else self._sink.read_observations_sync(run_id=self.manifest.run_id)
        return [obs for obs in rows if obs.is_done]

    def bind_sink(self, sink: ObservationSink) -> CollectResult:
        """Attach runtime ObservationSink handle without altering model fields."""
        object.__setattr__(self, "_sink", sink)
        return self


@dataclass(frozen=True)
class _PlannedCell:
    wrapper: ObservableWrapper
    record: Record
    system_block: str
    prompt_id: str | None
    prompt_template: str | None
    criterion: str | None
    output_schema: dict[str, Any] | None
    request_hash: str | None
    repeat_idx: int

    @property
    def backfill_key(self) -> ObservationKey:
        return (
            self.record.record_id,
            self.record.record_hash,
            self.wrapper.endpoint_id,
            self.request_hash or "",
            self.wrapper.model_alias,
            self.repeat_idx,
        )


@dataclass
class _ActiveSettings:
    corpus: str | CorpusConfig | None
    sink: str | SinkConfig
    reference_fields: list[str]
    system_prompt: str | None
    prompts: list[str]
    criteria: list[str]
    output_schema: str | dict[str, Any] | None
    params: GenerationParams | None
    provider: OpenRouterProviderConfig | None
    repeats: int
    concurrency: int
    backoff: BackoffConfig
    llm_endpoints: list[LLMEndpoint]
    custom_wrappers: list[ObservableWrapper]
    base_dir: Path


def _git_sha(base_dir: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base_dir, stderr=subprocess.PIPE).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=base_dir, stderr=subprocess.PIPE).decode().strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def _uv_lock_hash(base_dir: Path) -> str:
    lock_path = base_dir / "uv.lock"
    if lock_path.is_file():
        return hashlib.sha256(lock_path.read_bytes()).hexdigest()
    return "unavailable"


def _buttermilk_version() -> str:
    try:
        return importlib.metadata.version("buttermilk")
    except importlib.metadata.PackageNotFoundError:
        return "2.0.0.dev0"


def _load_base_raw_config(config: str | Path | CollectConfig | None) -> tuple[dict[str, Any], Path]:
    if isinstance(config, (str, Path)):
        cfg_path = Path(config)
        return load_raw_config(cfg_path), cfg_path.parent
    if isinstance(config, CollectConfig):
        return config.model_dump(mode="python"), Path.cwd()
    return {}, Path.cwd()


def _split_override_endpoints(
    raw: dict[str, Any],
    endpoints: Sequence[LLMEndpoint | ObservableWrapper] | None,
) -> tuple[list[LLMEndpoint], list[ObservableWrapper], bool]:
    if endpoints is None:
        return [], [], False
    llm_eps = [item for item in endpoints if not isinstance(item, ObservableWrapper)]
    custom_wrappers = [item for item in endpoints if isinstance(item, ObservableWrapper)]
    if llm_eps:
        raw["endpoints"] = llm_eps
        return llm_eps, custom_wrappers, False
    raw["endpoints"] = [{"id": "__placeholder__", "model": "__placeholder__"}]
    if raw.get("params") is None:
        raw["params"] = {"temperature": 0.0, "max_tokens": 1}
    return [], custom_wrappers, True


def _merge_active_settings(
    config: str | Path | CollectConfig | None,
    *,
    overrides: dict[str, Any],
    endpoints: Sequence[LLMEndpoint | ObservableWrapper] | None,
    has_records: bool,
) -> _ActiveSettings:
    raw, base_dir = _load_base_raw_config(config)
    for key, val in overrides.items():
        if val is not None:
            raw[key] = val
    if has_records and "corpus" not in raw:
        raw["corpus"] = "in_memory://records"

    _, custom_wrappers, replaced_by_custom = _split_override_endpoints(raw, endpoints)
    validated = CollectConfig.model_validate(raw)
    final_llm_eps = [] if replaced_by_custom else list(validated.endpoints)

    seen_ids: set[str] = set()
    for ep_id in [e.id for e in final_llm_eps] + [w.endpoint_id for w in custom_wrappers]:
        if ep_id in seen_ids:
            msg = f"Duplicate active endpoint id {ep_id!r}"
            raise ValueError(msg)
        seen_ids.add(ep_id)
    if not seen_ids:
        msg = "No active endpoints configured"
        raise ValueError(msg)

    raw_sink = validated.sink.model_dump() if isinstance(validated.sink, SinkConfig) else validated.sink
    resolved_sink = resolve_env_placeholders(raw_sink)
    final_sink: str | SinkConfig = SinkConfig.model_validate(resolved_sink) if isinstance(resolved_sink, dict) else str(resolved_sink)
    if isinstance(config, (str, Path)) and overrides.get("sink") is None:
        # Like corpus and prompts, a relative local sink in buttermilk.yaml is relative to that file, not the CWD;
        # otherwise re-running from another directory silently misses earlier results and re-pays for them.
        final_sink = _anchor_local_sink(final_sink, base_dir)

    resolved_corpus: str | CorpusConfig | None = None
    if not has_records:
        raw_corpus = validated.corpus.model_dump() if isinstance(validated.corpus, CorpusConfig) else validated.corpus
        resolved_c = resolve_env_placeholders(raw_corpus)
        resolved_corpus = CorpusConfig.model_validate(resolved_c) if isinstance(resolved_c, dict) else str(resolved_c)

    # Resolve ${VAR} everywhere except the secret-bearing fields and the methodological text, which stay as written: base_url, api_key and
    # headers are resolved only in memory when the request is built, and the manifest and config_hash record the
    # templates, so a token never reaches an output and rotating it does not look like a config change.
    kept_fields = (*ENDPOINT_SECRET_FIELDS, *METHOD_TEXT_FIELDS)
    resolved_llm_eps = [
        LLMEndpoint.model_validate(
            {
                **resolve_env_placeholders({k: v for k, v in ep.model_dump().items() if k not in kept_fields}),
                **{k: getattr(ep, k) for k in kept_fields},
            }
        )
        for ep in final_llm_eps
    ]
    for wrapper in custom_wrappers:
        validate_env_syntax(wrapper.headers)
        wrapper.resolve_runtime_headers()

    return _ActiveSettings(
        corpus=resolved_corpus,
        sink=final_sink,
        reference_fields=list(validated.reference_fields),
        system_prompt=validated.system_prompt,
        prompts=list(validated.prompts),
        criteria=list(validated.criteria),
        output_schema=validated.output_schema,
        params=validated.params,
        provider=validated.provider,
        repeats=validated.repeats,
        concurrency=validated.concurrency,
        backoff=validated.backoff,
        llm_endpoints=resolved_llm_eps,
        custom_wrappers=custom_wrappers,
        base_dir=base_dir,
    )


def _anchor_local_sink(sink: str | SinkConfig, base_dir: Path) -> str | SinkConfig:
    uri = sink.uri if isinstance(sink, SinkConfig) else sink
    if "://" in uri or Path(uri).is_absolute():
        return sink
    anchored = str(base_dir / uri) + ("/" if uri.endswith("/") else "")
    return sink.model_copy(update={"uri": anchored}) if isinstance(sink, SinkConfig) else anchored


def _require_valid_slice(*, limit: int | None, shard_index: int, shard_count: int) -> None:
    """Reject a bad limit or shard before anything loads, so records= and a corpus fail the same way."""
    if shard_count < 1:
        msg = f"shard_count must be >= 1, got {shard_count}"
        raise ValueError(msg)
    if shard_index < 0 or shard_index >= shard_count:
        msg = f"shard_index must be in [0, {shard_count}), got {shard_index}"
        raise ValueError(msg)
    if limit is not None and limit < 0:
        msg = f"limit must be >= 0, got {limit}"
        raise ValueError(msg)


def _load_active_records(
    settings: _ActiveSettings,
    *,
    records: Iterable[Record] | None,
    limit: int | None,
    smoke: int | None,
    shard_index: int,
    shard_count: int,
) -> list[Record]:
    if records is not None:
        loaded = list(records)
        require_unique_record_ids(loaded, source="records")
        for rec in loaded:
            assert_no_reference_fields(rec, settings.reference_fields)
        if shard_count > 1:
            loaded = [rec for idx, rec in enumerate(loaded) if idx % shard_count == shard_index]
        if limit is not None:
            loaded = loaded[:limit]
    else:
        assert settings.corpus is not None
        corpus_source: str | Path | CorpusConfig = settings.corpus
        if isinstance(corpus_source, str):
            candidate = settings.base_dir / corpus_source
            if candidate.exists():
                corpus_source = candidate
        elif isinstance(corpus_source, CorpusConfig):
            candidate = settings.base_dir / corpus_source.uri
            if candidate.exists():
                corpus_source = corpus_source.model_copy(update={"uri": str(candidate)})
        loaded = load_records(
            corpus_source,
            reference_fields=settings.reference_fields,
            limit=limit,
            shard_index=shard_index,
            shard_count=shard_count,
            require_unique_ids=True,
        )

    if smoke is not None:
        if smoke < 1:
            msg = f"smoke must be >= 1, got {smoke}"
            raise ValueError(msg)
        loaded = loaded[:smoke]
    return loaded


def _effective_custom_wrapper(
    wrapper: ObservableWrapper, *, repeats: int, concurrency: int, backoff: BackoffConfig, reference_fields: Sequence[str]
) -> ObservableWrapper:
    """A copy of a caller's wrapper with only the runner's decisions applied.

    Copying keeps every constructor argument the caller set (adapter, api_key, redactions, pricing, fn, auth ...).
    """
    effective = copy.copy(wrapper)
    effective.repeats = repeats
    effective.concurrency = concurrency
    effective.backoff = backoff
    effective.reference_fields = tuple(wrapper.reference_fields or reference_fields)
    return effective


def _plan_cells(
    settings: _ActiveSettings,
    records: list[Record],
    prices: DataSnapshot,
    started_at: datetime,
) -> tuple[list[_PlannedCell], dict[str, ResolvedEndpoint], dict[str, ProvenanceSnapshot]]:
    planned: list[_PlannedCell] = []
    manifest_endpoints: dict[str, ResolvedEndpoint] = {}
    provenance: dict[str, ProvenanceSnapshot] = {}

    for ep in settings.llm_endpoints:
        ep_params = ep.params or settings.params
        assert ep_params is not None
        resolved_base_url = str(resolve_env_placeholders(ep.base_url))
        resolved_chat_url = str(resolve_env_placeholders(ep.chat_url)) if ep.chat_url is not None else None
        if resolved_chat_url is not None:
            require_usable_base_url(resolved_chat_url, template=ep.target_url_template, endpoint_id=ep.id, field="chat_url")
        else:
            require_usable_base_url(resolved_base_url, template=ep.base_url, endpoint_id=ep.id)
        on_openrouter = is_openrouter_url(resolved_chat_url or resolved_base_url)
        # Resolved before the manifest and config_hash, which record what is actually sent.
        ep_params, filter_sent = with_default_safety_settings(ep_params, url=resolved_chat_url or resolved_base_url, model=ep.model)
        effective_provider = (ep.provider if ep.provider is not None else settings.provider) if on_openrouter else None

        api_key = resolve_endpoint_api_key(ep)
        ep_backoff = ep.backoff or settings.backoff
        ep_repeats = ep.repeats if ep.repeats is not None else settings.repeats
        ep_concurrency = ep.concurrency if ep.concurrency is not None else settings.concurrency
        adapter = OpenAIAdapter(
            ep.model_copy(update={"base_url": resolved_base_url, "chat_url": resolved_chat_url}),
            params=ep_params,
            provider=effective_provider,
            reference_fields=settings.reference_fields,
        )
        # The provider is identified from the resolved URL, which is used here only and never recorded.
        pricing = resolve_pricing(prices, ep.model, adapter.chat_completions_url(), started_at)
        if pricing is None:
            get_logger(endpoint=ep.id).warning(
                "price_not_found", model=ep.model, detail="genai-prices has no price for this model and URL; cost will be null"
            )
        elif not pricing.exact:
            get_logger(endpoint=ep.id).warning(
                "price_matched_inexactly",
                model=ep.model,
                priced_as=f"{pricing.prices.provider}/{pricing.prices.model}",
                detail="genai-prices matched this model to another listed model by a pattern; check the price applies",
            )
        wrapper = ObservableWrapper(
            endpoint_id=ep.id,
            endpoint_kind="llm",
            model_alias=ep.id,
            base_url=ep.target_url_template,
            provider_model_id=ep.model,
            headers=ep.headers,
            reference_fields=settings.reference_fields,
            repeats=ep_repeats,
            concurrency=ep_concurrency,
            backoff=ep_backoff,
            adapter=adapter,
            api_key=api_key,
            redactions={**placeholder_values(ep.api_key), **({"[api_key]": api_key} if api_key else {})},
            pricing=pricing,
            auth=resolve_auth(ep.auth),
        )
        wrapper.resolve_runtime_headers()  # fail at setup (and in --dry-run) on unset or malformed header values
        manifest_endpoints[ep.id] = ResolvedEndpoint(
            endpoint_kind="llm",
            adapter="openai_compatible",
            base_url=None if ep.chat_url is not None else ep.base_url,
            chat_url=ep.chat_url,
            model_or_path=ep.model,
            openrouter_provider=effective_provider.model_dump(exclude_none=True) if effective_provider else None,
            explicit_generation_params=ep_params.request_options(),
            content_filter_setting_sent=ContentFilterSettingSent.model_validate(filter_sent) if filter_sent else None,
            reference_fields=list(settings.reference_fields),
            operational_policy={
                "repeats": ep_repeats,
                "concurrency": ep_concurrency,
                "backoff": ep_backoff.model_dump(),
                "header_keys": sorted(ep.headers.keys()),
                **({"auth": auth_method(wrapper.auth)} if wrapper.auth is not None else {}),
            },
            config_hash=sha256_canonical(
                {
                    "id": ep.id,
                    "model": ep.model,
                    # Templates, not resolved values: secrets stay out, and rotating a token keeps the identity.
                    "base_url": None if ep.chat_url is not None else ep.base_url,
                    **({"chat_url": ep.chat_url} if ep.chat_url is not None else {}),
                    # Unset named fields are left out, so a newly added optional parameter does not change existing hashes;
                    # extra keys are included exactly as sent, nulls too.
                    "params": ep_params.request_options(),
                    "provider": effective_provider.model_dump() if effective_provider else None,
                    "reference_fields": settings.reference_fields,
                    "headers": ep.headers,
                }
            ),
            prices=pricing.prices if pricing is not None else None,
        )

        ep_system_text = resolve_text_or_path(
            ep.system_prompt if ep.system_prompt is not None else settings.system_prompt, base_dir=settings.base_dir
        )
        ep_schema = resolve_output_schema(ep.output_schema if ep.output_schema is not None else settings.output_schema, base_dir=settings.base_dir)
        ep_criteria = ep.criteria if ep.criteria is not None else settings.criteria
        ep_prompts = ep.prompts if ep.prompts is not None else settings.prompts

        criterion_items: list[tuple[str | None, str | None]] = (
            [resolve_criterion(c, base_dir=settings.base_dir) for c in ep_criteria] if ep_criteria else [(None, None)]
        )
        prompt_items: list[tuple[str | None, str | None]] = (
            [(p, resolve_text_or_path(p, base_dir=settings.base_dir)) for p in ep_prompts] if ep_prompts else [(None, None)]
        )

        # Prefix-major scheduler order: endpoint -> criterion -> prompt -> record -> repeat
        for criterion_label, criterion_rubric in criterion_items:
            system_block = assemble_system_block(ep_system_text, criterion_rubric, ep_schema)
            sys_hash = sha256_canonical(system_block) if system_block else None
            schema_hash = sha256_canonical(ep_schema) if ep_schema is not None else None
            for prompt_id, prompt_template in prompt_items:
                req_hash = compute_request_hash(system_block or None, prompt_template, criterion_label, ep_schema)
                provenance[req_hash] = ProvenanceSnapshot(
                    prompt_id=prompt_id,
                    criterion=criterion_label,
                    resolved_system_block_hash=sys_hash,
                    prompt_template_hash=sha256_canonical(prompt_template) if prompt_template is not None else None,
                    output_schema_hash=schema_hash,
                )
                for rec in records:
                    # Validate template & prefix ordering eagerly so --dry-run fails loudly on broken templates
                    adapter.build_messages(
                        rec,
                        system_block=system_block,
                        prompt_template=prompt_template,
                        criterion=criterion_label,
                    )
                    for repeat_idx in range(ep_repeats):
                        planned.append(
                            _PlannedCell(
                                wrapper=wrapper,
                                record=rec,
                                system_block=system_block,
                                prompt_id=prompt_id,
                                prompt_template=prompt_template,
                                criterion=criterion_label,
                                output_schema=ep_schema,
                                request_hash=req_hash,
                                repeat_idx=repeat_idx,
                            )
                        )

    for wrapper in settings.custom_wrappers:
        w_repeats = wrapper.repeats if wrapper.repeats is not None else settings.repeats
        w_concurrency = wrapper.concurrency if wrapper.concurrency is not None else settings.concurrency
        w_backoff = wrapper.backoff or settings.backoff
        effective_wrapper = _effective_custom_wrapper(
            wrapper, repeats=w_repeats, concurrency=w_concurrency, backoff=w_backoff, reference_fields=settings.reference_fields
        )
        manifest_endpoints[wrapper.endpoint_id] = ResolvedEndpoint(
            endpoint_kind=wrapper.endpoint_kind,
            adapter="http_endpoint",
            base_url=wrapper.base_url,
            model_or_path=wrapper.provider_model_id,
            openrouter_provider=None,
            explicit_generation_params=None,
            reference_fields=list(effective_wrapper.reference_fields),
            operational_policy={
                "repeats": w_repeats,
                "concurrency": w_concurrency,
                "backoff": w_backoff.model_dump(),
                "header_keys": sorted(wrapper.headers.keys()),
                **({"auth": auth_method(wrapper.auth)} if wrapper.auth is not None else {}),
            },
            config_hash=sha256_canonical(
                {
                    "id": wrapper.endpoint_id,
                    "kind": wrapper.endpoint_kind,
                    "base_url": wrapper.base_url,
                    "provider_model_id": wrapper.provider_model_id,
                    "reference_fields": effective_wrapper.reference_fields,
                    "headers": wrapper.headers,
                }
            ),
        )
        for rec in records:
            assert_no_reference_fields(rec, effective_wrapper.reference_fields)
            for repeat_idx in range(w_repeats):
                planned.append(
                    _PlannedCell(
                        wrapper=effective_wrapper,
                        record=rec,
                        system_block="",
                        prompt_id=None,
                        prompt_template=None,
                        criterion=None,
                        output_schema=None,
                        request_hash=None,
                        repeat_idx=repeat_idx,
                    )
                )

    return planned, manifest_endpoints, provenance


class _StreamingObservationWriter:
    """Persist observations in small immutable part files as they complete, so an interrupted run keeps its paid-for results.

    A batch is written when it reaches ``max_buffer`` observations, and ``run_age_ticker`` writes any observation that
    has waited ``max_age_s``, so a slow tail of in-flight calls cannot hold finished rows in memory.

    Each batch gets the next part number for this run and keeps it until written, so a retried write goes to the same
    part name: a write that landed but reported failure is not written twice. A failed write is logged and retried
    every ``max_age_s`` until writes have been failing for ``SINK_OUTAGE_LIMIT_S``, then raised. While writes are
    failing, ``add`` holds back once ``max_buffer`` rows are waiting, which pauses new calls instead of piling up rows.
    """

    def __init__(
        self,
        sink: ObservationSink,
        *,
        run_id: str,
        shard_index: int,
        max_buffer: int,
        max_age_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sink = sink
        self._run_id = run_id
        self._shard_index = shard_index
        self._max_buffer = max_buffer
        self._max_age_s = max_age_s
        self._clock = clock
        self._failing_since: float | None = None
        self._buffer: list[Observation] = []
        self._unwritten: list[tuple[int, list[Observation]]] = []  # numbered batches not yet written
        self._next_part = 0
        self._oldest: float | None = None
        self._lock = anyio.Lock()
        self.uris: list[str] = []
        self.written = 0
        self.ok_count = 0
        self.refusal_count = 0
        self.invalid_output_count = 0
        self.error_count = 0
        self.cost_usd = Decimal(0)
        self.cost_known = 0
        self.cost_unknown = 0

    async def add(self, obs: Observation) -> None:
        if not self._buffer and not self._unwritten:
            self._oldest = self._clock()
        self._buffer.append(obs)
        if len(self._buffer) >= self._max_buffer and self._failing_since is None:
            await self.flush()
        # Storage is down: hold this worker (so it starts no new call) until the age ticker's retries get through.
        while self._failing_since is not None and len(self._buffer) + sum(len(b) for _, b in self._unwritten) >= self._max_buffer:
            await anyio.sleep(self._max_age_s)

    def _due(self) -> bool:
        return bool(self._buffer or self._unwritten) and self._oldest is not None and self._clock() - self._oldest >= self._max_age_s

    async def drain(self) -> None:
        """Write everything, retrying through a storage outage until it is written or the outage limit raises."""
        await self.flush()
        while self._buffer or self._unwritten:
            await anyio.sleep(self._max_age_s)
            await self.flush()

    async def run_age_ticker(self) -> None:
        """Flush on age until cancelled; runs alongside the cells."""
        interval = min(0.25, self._max_age_s / 4)
        while True:
            await anyio.sleep(interval)
            if self._due():
                await self.flush()

    def _serialisable(self, obs: Observation) -> Observation:
        """Return ``obs`` if it can be written as JSON, else an error row that keeps what could not be written.

        The error row has status "error" (so a resume asks again), carries the serialisation error, and holds the
        repr of each field that could not be written; every other field is kept as it was. The platform's own value
        is not altered or dropped silently: the run goes on and the failure is logged.
        """
        try:
            obs.model_dump_json()
        except (ValueError, TypeError) as exc:  # PydanticSerializationError is a ValueError
            reason = f"{type(exc).__name__}: {exc}".encode("ascii", "backslashreplace").decode("ascii")
            update: dict[str, Any] = {"status": "error", "error_type": "unserialisable_observation", "error_class": "other"}
            update["error_message"] = f"observation could not be written as JSON ({reason}); raw_response holds the repr of what was received"
            kept: dict[str, str] = {}
            for name in ("raw_response", "parsed_output", "usage", "tokens"):
                value = getattr(obs, name)
                try:
                    pydantic_core.to_json(value)
                except (ValueError, TypeError):
                    kept[name] = repr(value)
            if "raw_response" in kept:
                update["raw_response"] = kept.pop("raw_response")
            elif obs.status == "ok":
                update["raw_response"] = repr(obs.raw_response)
            for name, text in kept.items():
                update[name] = {"unserialisable_repr": text}
            bad = obs.model_copy(update=update)
            if obs.status == "error":  # keep the original error as it was, and add this one
                bad = bad.model_copy(update={"error_message": f"{obs.error_message}; {update['error_message']}"})
            bad.model_dump_json()  # still unwritable: raises here, failing the run loudly instead of retrying as an outage
            get_logger(run_id=self._run_id).error("observation_not_serialisable", record_id=obs.record_id, endpoint_id=obs.endpoint_id, error=reason)
            return bad
        return obs

    async def flush(self, *, final: bool = False) -> None:
        async with self._lock:
            if self._buffer:
                # Serialise before the retried write: a row that cannot be written as JSON fails the same way every
                # time, so it must not look like a storage outage and hold up every part behind it.
                self._buffer = [self._serialisable(obs) for obs in self._buffer]
                self._unwritten.append((self._next_part, self._buffer))
                self._next_part += 1
                self._buffer, self._oldest = [], None
            while self._unwritten:
                part, batch = self._unwritten[0]
                try:
                    # A started write always completes, so a cancelled run never loses or double-writes a batch.
                    with anyio.CancelScope(shield=True):
                        uri = await self._sink.write_observations(batch, run_id=self._run_id, shard_index=self._shard_index, part_index=part)
                except Exception as exc:
                    # The batch stays in _unwritten, so the next attempt writes it to the same part.
                    now = self._clock()
                    self._failing_since = now if self._failing_since is None else self._failing_since
                    self._oldest = now
                    failing_for = now - self._failing_since
                    unsaved = len(self._buffer) + sum(len(b) for _, b in self._unwritten)
                    stop = final or failing_for >= SINK_OUTAGE_LIMIT_S
                    logger = get_logger(run_id=self._run_id)
                    (logger.error if stop else logger.warning)(
                        "sink_write_failed" if stop else "sink_write_failed_retrying",
                        error=repr(exc),
                        unsaved_observations=unsaved,
                        failing_for_s=round(failing_for, 1),
                        limit_s=SINK_OUTAGE_LIMIT_S,
                    )
                    if stop:
                        raise
                    return
                self._failing_since = None
                self._unwritten.pop(0)
                self.uris.append(uri)
                self.written += len(batch)
                self.ok_count += sum(1 for o in batch if o.status == "ok")
                self.refusal_count += sum(1 for o in batch if o.error_class == "refusal")
                self.invalid_output_count += sum(1 for o in batch if o.error_class == "invalid_output")
                self.error_count += sum(1 for o in batch if not o.is_done)
                for o in batch:
                    if o.cost is not None and o.cost.total_usd is None:
                        self.cost_unknown += 1
                    elif o.cost is not None and o.cost.total_usd is not None:
                        self.cost_usd += o.cost.total_usd
                        self.cost_known += 1


def _done_keys_under_current_config(
    prior: Iterable[Observation],
    planned: list[_PlannedCell],
    current: dict[str, ResolvedEndpoint],
    sink: ObservationSink,
) -> set[ObservationKey]:
    """Return the backfill keys already collected *under the current endpoint config*, refusing when that is ambiguous.

    The backfill key identifies an endpoint by its id only, so a prior ok row counts as done only if the manifest it
    was written under records the same config_hash for that endpoint (model, base_url, params, provider, headers,
    reference_fields). If the sink holds rows that would match a planned cell but were made under another config, and
    nothing at all under the current one, the researcher has changed the endpoint under the same id: refuse rather
    than guess. One ``backfill=False`` run starts the new config; after that, resume works normally and counts only
    rows made under it.

    ``prior`` is consumed one row at a time and only planned keys are kept, so a resume over a long run's sink does not
    hold its rows in memory.
    """
    manifests: dict[str, RunManifest] | None = None
    planned_keys = {cell.backfill_key for cell in planned}
    done: set[ObservationKey] = set()
    started: set[str] = set()
    stale: dict[str, set[str]] = {}
    for obs in prior:
        if obs.endpoint_id not in current:
            continue
        if manifests is None:
            manifests = sink.read_manifests_sync()
        prior_manifest = manifests.get(obs.manifest_id)
        if prior_manifest is None:
            msg = f"Cannot verify backfill: observations for endpoint {obs.endpoint_id!r} reference manifest {obs.manifest_id!r}, which is missing from {sink.uri}"
            raise ValueError(msg)
        prior_ep = prior_manifest.endpoints.get(obs.endpoint_id)
        if prior_ep is not None and prior_ep.config_hash == current[obs.endpoint_id].config_hash:
            started.add(obs.endpoint_id)
            if obs.is_done and obs.backfill_key in planned_keys:
                done.add(obs.backfill_key)
        elif obs.is_done and obs.backfill_key in planned_keys:  # an old config's failed calls block nothing
            stale.setdefault(obs.endpoint_id, set()).add(prior_manifest.run_id)
    for endpoint_id in sorted(set(stale) - started):
        msg = (
            f"Endpoint {endpoint_id!r} has changed since run(s) {sorted(stale[endpoint_id])} wrote observations to {sink.uri} "
            f"(config_hash is now {current[endpoint_id].config_hash}: model, base_url, params, provider, headers or "
            "reference_fields differ), and nothing has been collected under the new config yet. Rows made under the old "
            "config are never counted as done for the new one. To start the new config in this sink, run once with "
            "backfill=False / --no-backfill once (this re-collects every planned cell; old rows stay, tagged by their "
            "manifest), then re-run normally to resume. Otherwise use a new endpoint id or a new sink."
        )
        raise ValueError(msg)
    return done


async def _execute_cells(
    todo: list[_PlannedCell],
    manifest: RunManifest,
    *,
    default_concurrency: int,
    transport: httpx.AsyncBaseTransport | None,
    on_observation: Callable[[Observation], Awaitable[None]],
) -> None:
    # Group sequentially by endpoint to preserve prefix-major cache locality while bounding per-endpoint concurrency
    idx = 0
    while idx < len(todo):
        ep_id = todo[idx].wrapper.endpoint_id
        end = idx
        while end < len(todo) and todo[end].wrapper.endpoint_id == ep_id:
            end += 1

        wrapper = todo[idx].wrapper
        conc = wrapper.concurrency if wrapper.concurrency is not None else default_concurrency
        client = build_http_client(
            headers=wrapper.resolve_runtime_headers(),
            policy=wrapper.backoff or BackoffConfig(),
            concurrency=conc,
            transport=transport,
            auth=wrapper.auth,
        )

        async with client:
            # `conc` workers take cells in plan order from one shared iterator, so memory does not grow with the plan.
            async def _worker(cells: Iterator[_PlannedCell], http: httpx.AsyncClient = client) -> None:
                for cell in cells:
                    obs = await cell.wrapper.call(
                        cell.record,
                        manifest,
                        client=http,
                        system_block=cell.system_block,
                        prompt_id=cell.prompt_id,
                        prompt_template=cell.prompt_template,
                        criterion=cell.criterion,
                        output_schema=cell.output_schema,
                        request_hash=cell.request_hash,
                        repeat_idx=cell.repeat_idx,
                    )
                    await on_observation(obs)

            shared = iter(todo[idx:end])
            async with anyio.create_task_group() as tg:
                for _ in range(min(conc, end - idx)):
                    tg.start_soon(_worker, shared)

        idx = end


async def collect(
    config: str | Path | CollectConfig | None = None,
    *,
    records: Iterable[Record] | None = None,
    corpus: str | Path | CorpusConfig | None = None,
    endpoints: Sequence[LLMEndpoint | ObservableWrapper] | None = None,
    prompts: Sequence[str | Path] | None = None,
    system_prompt: str | Path | None = None,
    output_schema: str | Path | dict[str, Any] | None = None,
    params: GenerationParams | None = None,
    provider: OpenRouterProviderConfig | None = None,
    sink: str | Path | SinkConfig | None = None,
    reference_fields: Sequence[str] | None = None,
    criteria: Sequence[str] | None = None,
    repeats: int | None = None,
    concurrency: int | None = None,
    backoff: BackoffConfig | None = None,
    backfill: bool = True,
    dry_run: bool = False,
    smoke: int | None = None,
    limit: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
) -> CollectResult:
    """Execute a stateless observation collection sweep with dry-run, smoke, and backfill."""
    configure_otel_if_enabled()
    _require_valid_slice(limit=limit, shard_index=shard_index, shard_count=shard_count)
    overrides = {
        "corpus": str(corpus) if isinstance(corpus, Path) else corpus,
        "sink": str(sink) if isinstance(sink, Path) else sink,
        "reference_fields": list(reference_fields) if reference_fields is not None else None,
        "system_prompt": str(system_prompt) if system_prompt is not None else None,
        "prompts": [str(p) for p in prompts] if prompts is not None else None,
        "criteria": list(criteria) if criteria is not None else None,
        "output_schema": str(output_schema) if isinstance(output_schema, Path) else output_schema,
        "params": params,
        "provider": provider,
        "repeats": repeats,
        "concurrency": concurrency,
        "backoff": backoff,
    }
    settings = _merge_active_settings(
        config,
        overrides=overrides,
        endpoints=endpoints,
        has_records=records is not None,
    )
    loaded_records = _load_active_records(
        settings,
        records=records,
        limit=limit,
        smoke=smoke,
        shard_index=shard_index,
        shard_count=shard_count,
    )
    started_at = datetime.now(tz=UTC)
    has_llm = bool(settings.llm_endpoints)
    # A live run downloads current prices once; a dry run uses the bundled data (its only network call is an auth: google
    # login fetching its first token).
    price_snapshot, price_data, refresh_failure = await anyio.to_thread.run_sync(lambda: load_price_data(refresh=has_llm and not dry_run))
    if refresh_failure is not None:
        get_logger().warning("price_refresh_failed", error=refresh_failure, using=price_data.data)
    planned, manifest_endpoints, provenance = _plan_cells(settings, loaded_records, price_snapshot, started_at)

    sink_obj = ObservationSink(settings.sink)
    existing: set[ObservationKey] = set()
    if backfill:
        existing = await anyio.to_thread.run_sync(
            lambda: _done_keys_under_current_config(sink_obj.iter_observations_sync(), planned, manifest_endpoints, sink_obj)
        )
    todo = [cell for cell in planned if cell.backfill_key not in existing]
    skipped = len(planned) - len(todo)

    run_id = uuid.uuid4().hex
    manifest = RunManifest(
        schema_version=SCHEMA_VERSION,
        manifest_id=uuid.uuid4().hex,
        run_id=run_id,
        created_at=started_at,
        buttermilk_version=_buttermilk_version(),
        study_git_sha=_git_sha(settings.base_dir),
        uv_lock_hash=_uv_lock_hash(settings.base_dir),
        endpoints=manifest_endpoints,
        request_provenance=provenance,
        execution_env=ExecutionEnvMetadata(
            runner_type="local",
            concurrency=settings.concurrency,
            backoff=settings.backoff.model_dump(),
            python_version=platform.python_version(),
            os_platform=platform.system(),
            cli_flags={
                "backfill": backfill,
                "dry_run": dry_run,
                "smoke": smoke,
                "limit": limit,
                "shard_index": shard_index,
                "shard_count": shard_count,
            },
        ),
        prices=price_data if has_llm else None,
    )

    logger = get_logger(run_id=run_id)
    logger.info(
        "collect_planned",
        planned=len(planned),
        pending=len(todo),
        skipped_backfill=skipped,
        dry_run=dry_run,
    )
    for endpoint_id, resolved in manifest_endpoints.items():
        if resolved.content_filter_setting_sent is None:
            logger.warning(
                "no_recognised_content_filter_setting",
                endpoint=endpoint_id,
                message=(
                    "buttermilk sent no content-filter setting it recognises for this endpoint (content_filter_setting_sent is "
                    "null). Any options in params or in the request are sent as written and recorded; buttermilk does not "
                    "interpret them. Otherwise the platform's own default applies, and buttermilk does not know what it is."
                ),
            )

    # Get each login's first token now (in --dry-run too), so a missing package or a bad login fails before any cell runs.
    for auth in {id(cell.wrapper.auth): cell.wrapper.auth for cell in todo}.values():
        if isinstance(auth, GoogleAuth):
            await auth.token()

    if dry_run:
        return CollectResult(
            manifest=manifest,
            sink_uri=sink_obj.uri,
            dry_run=True,
            pending_count=len(todo),
            skipped_backfill=skipped,
        ).bind_sink(sink_obj)

    await sink_obj.write_manifest(manifest)
    writer = _StreamingObservationWriter(
        sink_obj,
        run_id=run_id,
        shard_index=shard_index,
        max_buffer=FLUSH_MAX_OBSERVATIONS,
        max_age_s=FLUSH_MAX_AGE_S,
    )
    try:
        async with anyio.create_task_group() as flush_tg:
            flush_tg.start_soon(writer.run_age_ticker)
            await _execute_cells(
                todo,
                manifest,
                default_concurrency=settings.concurrency,
                transport=transport,
                on_observation=writer.add,
            )
            await writer.drain()
            flush_tg.cancel_scope.cancel()
    finally:
        # Persist everything that completed even when the run is cancelled (Ctrl-C, SIGTERM) or a cell raised.
        with anyio.CancelScope(shield=True):
            await writer.flush(final=True)

    if smoke is not None:
        await _verify_smoke_persistence(sink_obj, manifest, expected=writer.written)

    logger.info(
        "collect_finished", written=writer.written, ok=writer.ok_count, refusal=writer.refusal_count, error=writer.error_count, parts=len(writer.uris)
    )
    return CollectResult(
        manifest=manifest,
        sink_uri=sink_obj.uri,
        observation_uris=writer.uris,
        observations_written=writer.written,
        skipped_backfill=skipped,
        ok_count=writer.ok_count,
        refusal_count=writer.refusal_count,
        invalid_output_count=writer.invalid_output_count,
        error_count=writer.error_count,
        dry_run=False,
        pending_count=len(todo),
        cost_usd=writer.cost_usd if writer.cost_known or not writer.cost_unknown else None,
        cost_unknown=writer.cost_unknown,
    ).bind_sink(sink_obj)


async def _verify_smoke_persistence(sink: ObservationSink, manifest: RunManifest, *, expected: int) -> None:
    """--smoke contract: read back this run's manifest and observations and fail loudly if anything is missing."""
    stored = await sink.read_observations(run_id=manifest.run_id)
    if len(stored) != expected:
        msg = f"Smoke check failed: wrote {expected} observations for run {manifest.run_id} but read back {len(stored)} from {sink.uri}"
        raise RuntimeError(msg)
    persisted = await sink.read_manifest(manifest.manifest_id)
    if persisted != manifest:
        msg = f"Smoke check failed: manifest {manifest.manifest_id} read back from {sink.uri} does not match the written manifest"
        raise RuntimeError(msg)
