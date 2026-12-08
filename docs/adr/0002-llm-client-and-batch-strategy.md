# Replace LiteLLM and Bespoke Wrappers with pydantic-ai-slim and ObservationProducer

## Context and Problem Statement

Buttermilk v1 routed interactive LLM calls through `litellm` while preserving separate direct SDK paths across batch managers, Vertex context caching, embeddings, image generation, and twenty-plus toxicity/moderation subclasses. Following two 2026 `litellm` PyPI supply-chain compromises, recurring provider/schema translation bugs, and heavy transitive ML dependencies (`torch`, `transformers`, `boto3`, Azure moderation SDKs), how should v2.0 execute LLM calls, batch requests, embeddings, and non-LLM classifiers?

## Considered Options

- Keep `litellm` as the central router alongside v1 batch, toxicity, and image generation wrappers.
- Standardize on `pydantic-ai-slim` (`pydantic_ai.direct` and `pydantic_ai.direct.model_request_batch` / `Model.batch_*` for OpenAI, Anthropic, and Gemini Developer APIs), paired with thin official-SDK `BatchProducer` adapters for platforms PydanticAI batch excludes (Vertex AI multi-provider batch over `gs://` via `google-genai`, Azure batch via `openai.AzureOpenAI`, and OpenRouter batch via OpenAI-compatible/optional HTTP adapter), optional `[embed]` (`fastembed` + `chonkie`), and a minimal `ObservationProducer` protocol for COTS predictors.
- Maintain custom raw `httpx` REST wrappers for every model provider inside Buttermilk.

## Decision Outcome

Chosen option: "Standardize on `pydantic-ai-slim` (`pydantic_ai.direct.model_request_batch`), thin official-SDK `BatchProducer` adapters where PydanticAI batch lacks coverage, optional `[embed]`, and `ObservationProducer`", because removing `litellm` eliminates supply-chain exposure while sharing typed Pydantic output validation across sync and batch paths, and thin official-SDK batch adapters handle Vertex AI (`gs://`), Azure deployments, and OpenRouter without re-inventing v1 wrapper layers.

### Consequences

- Good, because `litellm`, `toxicity/`, `imagegen`, and duplicated v1 `batch/` YAML-mapping layers are removed cleanly.
- Good, because `fastembed` and `chonkie` move to an optional `[embed]` extra, keeping `torch`, `transformers`, and ONNX runtimes out of core installs when using remote APIs.
- Good, because `hosting_provider` and `serving_region` remain explicit across direct (`[openai]`, `[anthropic]`, `[google]`), `[openrouter]`, `[vertex]`, and `[azure]` extras.
- Bad, because PydanticAI's batch API excludes Vertex AI (`gs://` GCS JSONL jobs), Azure OpenAI (`AzureOpenAI` deployment/endpoint `api_version` batches), and OpenRouter, requiring three intentionally thin `BatchProducer` adapters maintained under optional extras.
- Bad, because researchers using COTS moderation APIs or local ML weights must implement lightweight optional `ObservationProducer` adapters (`[evals]` / `[ml-heavy]`).

## History

- Superseded v1 position: v1 migrated online agents from a `ClientType` enum to `LiteLLMWrapper` (`litellm`), while leaving direct `google.genai`, `openai`, `vertexai`, `huggingface_hub`, `replicate`, `boto3`, and `azure` SDK callers scattered across `batch/`, `toxicity/`, `imagegen.py`, and `embeddings.py`.
