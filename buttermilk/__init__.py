# SPDX-License-Identifier: GPL-3.0-or-later
"""Buttermilk v2.0 public package surface."""

from __future__ import annotations

import importlib.metadata

from buttermilk.adapters import OpenAIAdapter, ParsedResponse
from buttermilk.config import (
    BackoffConfig,
    CollectConfig,
    CorpusConfig,
    GenerationParams,
    LLMEndpoint,
    OpenRouterProviderConfig,
    SinkConfig,
    export_config_schema,
    load_config,
    load_records,
)
from buttermilk.cost import Cost, EndpointPrices, PriceData
from buttermilk.runner import CollectResult, collect
from buttermilk.schemas import (
    ContentPart,
    ExecutionEnvMetadata,
    FailedAttempt,
    Observation,
    ObservationRecordRef,
    ProvenanceSnapshot,
    Record,
    RecordHashEntry,
    ResolvedEndpoint,
    RunManifest,
    SentRequest,
)
from buttermilk.sink import BackfillKeyFilter, ObservationSink
from buttermilk.wrapper import ObservableWrapper, http_endpoint

try:
    __version__ = importlib.metadata.version("buttermilk")
except importlib.metadata.PackageNotFoundError:
    __version__ = "2.0.0.dev0"

__all__ = [
    "BackfillKeyFilter",
    "BackoffConfig",
    "CollectConfig",
    "CollectResult",
    "ContentPart",
    "CorpusConfig",
    "Cost",
    "EndpointPrices",
    "ExecutionEnvMetadata",
    "FailedAttempt",
    "GenerationParams",
    "LLMEndpoint",
    "ObservableWrapper",
    "Observation",
    "ObservationRecordRef",
    "ObservationSink",
    "OpenAIAdapter",
    "OpenRouterProviderConfig",
    "ParsedResponse",
    "PriceData",
    "ProvenanceSnapshot",
    "Record",
    "RecordHashEntry",
    "ResolvedEndpoint",
    "RunManifest",
    "SentRequest",
    "SinkConfig",
    "__version__",
    "collect",
    "export_config_schema",
    "http_endpoint",
    "load_config",
    "load_records",
]
