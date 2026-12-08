# Replace LiteLLM and Bespoke Wrappers with pydantic-ai-slim and ObservationProducer

## Context and Problem Statement

Buttermilk v1 routed interactive LLM calls through `litellm` while preserving separate direct SDK paths across batch managers, Vertex context caching, embeddings, image generation, and twenty-plus toxicity/moderation subclasses. Following two 2026 `litellm` PyPI supply-chain compromises, recurring provider/schema translation bugs, and heavy transitive ML dependencies (`torch`, `transformers`, `boto3`, Azure moderation SDKs), how should v2.0 execute LLM calls, batch requests, embeddings, and non-LLM classifiers?

## Considered Options

- Keep `litellm` as the central router alongside v1 batch, toxicity, and image generation wrappers.
- Standardize on `pydantic-ai-slim` (`pydantic_ai.direct`, `BatchModelRequests`, `Embedder`, and OpenRouter/OpenAI-compatible routing), `fastembed` + `chonkie` for local ONNX embeddings and chunking, and a minimal optional `ObservationProducer` protocol for COTS/external predictors.
- Maintain custom raw `httpx` REST wrappers per model provider inside Buttermilk.

## Decision Outcome

Chosen option: "Standardize on `pydantic-ai-slim`, `fastembed` + `chonkie`, and a minimal optional `ObservationProducer` protocol", because `pydantic-ai-slim` eliminates `litellm` supply-chain exposure while sharing typed Pydantic structured output contracts across sync and batch execution, and `ObservationProducer` decouples external COTS predictors from core installs.

### Consequences

- Good, because `litellm`, `toxicity/`, `imagegen`, and duplicated `batch/` JSONL provider code are removed completely with zero shims.
- Good, because `fastembed` and `chonkie` provide local embeddings and deterministic chunking without requiring `torch` or `transformers` in core dependencies.
- Bad, because researchers using COTS moderation APIs or bespoke local models must implement or install lightweight optional `ObservationProducer` adapters.
- Bad, because non-OpenAI-compatible endpoints outside `pydantic-ai-slim` built-in providers rely on OpenRouter/compatible gateways or custom model providers.

## History

- Superseded v1 position: v1 migrated online agents from a `ClientType` enum to `LiteLLMWrapper` (`litellm`), while leaving direct `google.genai`, `openai`, `vertexai`, `huggingface_hub`, `replicate`, `boto3`, and `azure` SDK callers in `batch/`, `toxicity/`, `imagegen.py`, and `embeddings.py`.
