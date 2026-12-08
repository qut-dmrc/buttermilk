# Unify Observation Calls in a Generic httpx Observable API Wrapper with an OpenRouter-Default Adapter

## Context and Problem Statement

Buttermilk v1 routed interactive LLM calls through `litellm` while preserving separate direct SDK paths across batch managers, Vertex context caching, embeddings, image generation, and twenty-plus toxicity/moderation subclasses. An interim v2 draft proposed `pydantic-ai-slim`, `genai-prices`, `models-dev`, and vendor-specific `BatchProducer` adapters, which still preserved a multi-SDK matrix and batch bijection complexity before live async/streaming and prefix caching were proven. How should v2.0 execute LLM, COTS, and data API calls?

## Considered Options

- Keep `litellm` or `pydantic-ai-slim` with vendor SDK matrices and provider-specific `BatchProducer` hierarchies.
- Unify all external API calls (LLM/omnimodal endpoints, external COTS moderation APIs, and REST/GraphQL data sources) behind one generic `httpx` Observable API Wrapper (`ObservableWrapper`) and one thin OpenAI-compatible `httpx` LLM adapter (`OpenAIAdapter`) defaulting `base_url` to OpenRouter (`https://openrouter.ai/api/v1`, overridable for direct OpenAI-compatible APIs or local `vLLM`/`Ollama`), deferring all Batch APIs out of v2.0 in favor of live async/streaming and 90% prefix caching.
- Maintain separate bespoke wrapper hierarchies for `llm`, `cots`, `embedding`, and `batch` producers.

## Decision Outcome

Chosen option: "Unify all external API calls behind one generic `httpx` Observable API Wrapper and one thin OpenRouter-default OpenAI-compatible `httpx` adapter, deferring Batch APIs out of v2.0", because one `httpx` wrapper eliminates supply-chain and SDK-matrix bloat, preserves untouched wire `raw_response` JSON by default, supports OpenRouter `provider`/`zdr` routing and deterministic single leading system-block prefix caching with Anthropic `cache_control` breakpoints, and ships live async/streaming + prefix caching first without premature batch-bijection machinery.

### Consequences

- Good, because `litellm`, `pydantic-ai-slim` (`TestModel`/`FunctionModel`), `genai-prices`, `models-dev`, `toxicity/`, `imagegen`, and separate `llm`/`cots`/`embedding`/`batch` producer hierarchies are removed cleanly.
- Good, because researchers can target OpenRouter (`https://openrouter.ai/api/v1`), direct OpenAI-compatible endpoints, or local `vLLM`/`Ollama` servers through one adapter without vendor SDK extras (`[openai]`, `[anthropic]`, `[google]`, `[openrouter]`, `[vertex]`, `[azure]`).
- Good, because optional structured JSON-schema validation and LLM usage/cost surfacing run alongside the wrapper without ever stripping or mutating `raw_response`.
- Bad, because asynchronous provider Batch APIs (`BatchProducer`, `batch_index`, `custom_id` batch bijection) are deferred out of v2.0; high-volume sweeps use live async/streaming concurrency with prefix caching.

## History

- Superseded v1 position: v1 migrated online agents from a `ClientType` enum to `LiteLLMWrapper` (`litellm`), while leaving direct `google.genai`, `openai`, `vertexai`, `huggingface_hub`, `replicate`, `boto3`, and `azure` SDK callers scattered across `batch/`, `toxicity/`, `imagegen.py`, and `embeddings.py`.
- Superseded early v2 draft: proposed `pydantic-ai-slim` (`pydantic_ai.direct` and `model_request_batch`), thin official-SDK `BatchProducer` adapters for `[vertex]`/`[azure]`/`[openrouter]`, `[embed]` (`fastembed` + `chonkie`), and `ObservationProducer` hierarchies.
