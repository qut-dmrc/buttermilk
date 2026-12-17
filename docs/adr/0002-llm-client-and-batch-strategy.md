# Unify Observation Calls in a Generic httpx Observable API Wrapper with an OpenRouter-Default Adapter

## Context and Problem Statement

Buttermilk v1 routed interactive LLM calls through `litellm` while preserving separate direct SDK paths across batch managers, Vertex context caching, embeddings, image generation, and twenty-plus toxicity/moderation subclasses. An interim v2 draft proposed `pydantic-ai-slim`, `genai-prices`, `models-dev`, and vendor-specific `BatchProducer` adapters, which still preserved a multi-SDK matrix and batch bijection complexity before live async/streaming and prefix caching were proven. How should v2.0 execute LLM, COTS, and data API calls?

## Considered Options

- Keep `litellm` or `pydantic-ai-slim` with vendor SDK matrices and provider-specific `BatchProducer` hierarchies.
- Unify all external API calls (LLM/omnimodal endpoints, external COTS moderation APIs, and REST/GraphQL data sources) behind one generic `httpx` Observable API Wrapper (`ObservableWrapper`) and one thin OpenAI-compatible `httpx` LLM adapter (`OpenAIAdapter`) defaulting `base_url` to OpenRouter (`https://openrouter.ai/api/v1`, overridable for direct OpenAI-compatible APIs or local `vLLM`/`Ollama`), deferring all Batch APIs out of v2.0 in favor of live async/streaming and 90% prefix caching.
- Maintain separate bespoke wrapper hierarchies for `llm`, `cots`, `embedding`, and `batch` producers.

Token counts and costs (added 2026-12) were a separate question: how should each LLM observation record what it cost?

- Leave cost to each study: save `usage` verbatim and let researchers price it.
- Have researchers declare per-endpoint prices in `buttermilk.yaml`.
- Keep a price table inside buttermilk.
- Use a maintained price library, `genai-prices`, for usage extraction, model matching, price data and arithmetic.

## Decision Outcome

Chosen option: "Unify all external API calls behind one generic `httpx` Observable API Wrapper and one thin OpenRouter-default OpenAI-compatible `httpx` adapter, deferring Batch APIs out of v2.0", because one `httpx` wrapper eliminates supply-chain and SDK-matrix bloat, preserves untouched wire `raw_response` JSON by default, supports OpenRouter `provider`/`zdr` routing and deterministic single leading system-block prefix caching with Anthropic `cache_control` breakpoints, and ships live async/streaming + prefix caching first without premature batch-bijection machinery.

Chosen option for token counts and costs: "Use `genai-prices`", because prices change often and a maintained library is the only option that neither buttermilk nor researchers have to keep up to date. Every LLM observation carries `tokens` (the library's reading of `usage`) and `cost` (`total_usd`, `source`, `reason`, and the library's input/output split) next to the verbatim `usage`. Buttermilk adds only what the library does not do: billed output is `total_tokens - prompt_tokens` when a total is reported (so reasoning counts once whether or not a provider includes it in `completion_tokens`), and OpenRouter's own `usage.cost` is the total when present (plus the upstream charge on BYOK requests). A live run downloads current prices once at the start and falls back to the bundled data with a warning; a dry run makes no download. The run manifest records the library version, which data was used, and each endpoint's unit prices; prices stay out of `config_hash`. A `publisher/model` id that the library does not match whole is looked up once as that publisher's exact model, and only an exact listing counts. When the library cannot price a model, or the usage is missing or impossible, cost is `null` with a reason and a warning, never 0. `tokens` keeps the library's overlapping classes: `input_tokens` includes cache reads and writes, and `output_tokens` includes reasoning.

### Consequences

- Good, because `litellm`, `pydantic-ai-slim` (`TestModel`/`FunctionModel`), `models-dev`, `toxicity/`, `imagegen`, and separate `llm`/`cots`/`embedding`/`batch` producer hierarchies are removed cleanly.
- Good, because researchers can target OpenRouter (`https://openrouter.ai/api/v1`), direct OpenAI-compatible endpoints, or local `vLLM`/`Ollama` servers through one adapter without vendor SDK extras (`[openai]`, `[anthropic]`, `[google]`, `[openrouter]`, `[vertex]`, `[azure]`).
- Good, because optional structured JSON-schema validation and LLM usage/cost surfacing run alongside the wrapper without ever stripping or mutating `raw_response`.
- Good, because costs follow published prices without anyone in buttermilk or a study maintaining a price table, and the manifest explains every old figure.
- Bad, because a calculated cost is tokens x list prices, not an invoice: regional surcharges, service tiers, discounts and charges the usage does not report (such as cache storage) are not included, and a model the library does not match (including a provider-prefixed id it does not recognise) gets no cost.
- Bad, because `genai-prices` adds a core dependency (with its own HTTP client, `httpx2`) and a download from its price service at the start of each live run.
- Bad, because asynchronous provider Batch APIs (`BatchProducer`, `batch_index`, `custom_id` batch bijection) are deferred out of v2.0; high-volume sweeps use live async/streaming concurrency with prefix caching.

## History

- Superseded v1 position: v1 migrated online agents from a `ClientType` enum to `LiteLLMWrapper` (`litellm`), while leaving direct `google.genai`, `openai`, `vertexai`, `huggingface_hub`, `replicate`, `boto3`, and `azure` SDK callers scattered across `batch/`, `toxicity/`, `imagegen.py`, and `embeddings.py`.
- Superseded v2 position on prices (until 2026-12): `genai-prices` was removed with `litellm` and `models-dev` to keep the core lean, leaving cost to whatever the provider put in `usage`. A drafted alternative of researcher-declared prices in `buttermilk.yaml` was dropped before release because it made every study maintain a price table; `litellm` stays excluded as too heavy.
- Superseded early v2 draft: proposed `pydantic-ai-slim` (`pydantic_ai.direct` and `model_request_batch`), thin official-SDK `BatchProducer` adapters for `[vertex]`/`[azure]`/`[openrouter]`, `[embed]` (`fastembed` + `chonkie`), and `ObservationProducer` hierarchies.
