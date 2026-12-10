# SPDX-License-Identifier: GPL-3.0-or-later
"""Buttermilk v2.0 public package surface."""

from __future__ import annotations

import importlib.metadata

from buttermilk.config import (
    BackoffConfig,
    CollectConfig,
    CorpusConfig,
    GenerationParams,
    LLMEndpoint,
    MCPServerConfig,
    OpenRouterProviderConfig,
    SinkConfig,
    export_config_schema,
    load_config,
    load_records,
)
from buttermilk.schemas import (
    ContentPart,
    ExecutionEnvMetadata,
    Observation,
    ObservationRecordRef,
    ProvenanceSnapshot,
    Record,
    RecordHashEntry,
    ResolvedEndpoint,
    RunManifest,
)

try:
    __version__ = importlib.metadata.version("buttermilk")
except importlib.metadata.PackageNotFoundError:
    __version__ = "2.0.0.dev0"

__all__ = [
    "BackoffConfig",
    "CollectConfig",
    "ContentPart",
    "CorpusConfig",
    "ExecutionEnvMetadata",
    "GenerationParams",
    "LLMEndpoint",
    "MCPServerConfig",
    "Observation",
    "ObservationRecordRef",
    "OpenRouterProviderConfig",
    "ProvenanceSnapshot",
    "Record",
    "RecordHashEntry",
    "ResolvedEndpoint",
    "RunManifest",
    "SinkConfig",
    "__version__",
    "export_config_schema",
    "load_config",
    "load_records",
]
