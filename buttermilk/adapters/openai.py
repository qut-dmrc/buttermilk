# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin OpenAI-compatible httpx adapter defaulting base_url to OpenRouter."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import jinja2
import jsonschema
from pydantic import BaseModel, ConfigDict

from buttermilk.config import GenerationParams, LLMEndpoint, OpenRouterProviderConfig, chat_completions_url, is_openrouter_url
from buttermilk.schemas import ContentPart, Record, RunManifest, assert_no_reference_fields

# Sent to a google/ model on a Vertex AI host unless params already set extra_body.google.safety_settings.
VERTEX_GEMINI_SAFETY_DEFAULT: list[dict[str, str]] = [
    {"category": category, "threshold": "BLOCK_NONE"}
    for category in ("HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_DANGEROUS_CONTENT")
]


def with_default_safety_settings(params: GenerationParams, *, url: str, model: str) -> tuple[GenerationParams, dict[str, Any] | None]:
    """Add VERTEX_GEMINI_SAFETY_DEFAULT for a google/ model on a Vertex AI host, unless params set extra_body.google.safety_settings.

    Returns the params to send and the content-filter setting sent, as {"source", "setting"}: "params" when the
    researcher set it, "buttermilk_default" when buttermilk added it. None when buttermilk sent no setting it recognises.
    Fails at setup if the setting is in the wrong place or the default cannot be added.
    """
    host = (urlparse(url).hostname or "").lower()
    on_vertex = host == "aiplatform.googleapis.com" or host.endswith("-aiplatform.googleapis.com")
    if not (on_vertex and model.startswith("google/")):
        return params, None
    extras = copy.deepcopy(params.model_extra or {})
    top_level = extras.get("google")
    if isinstance(top_level, dict) and "safety_settings" in top_level:
        # Google documents only extra_body.google for Gemini options on its OpenAI-compatible API.
        msg = f"Endpoint model {model!r}: put safety_settings under params extra_body.google.safety_settings, not google.safety_settings."
        raise ValueError(msg)
    extra_body = extras.setdefault("extra_body", {})
    google = extra_body.setdefault("google", {}) if isinstance(extra_body, dict) else None
    if not isinstance(google, dict):
        msg = (
            f"Cannot add the default safety_settings for {model!r}: params extra_body and extra_body.google must be objects. "
            "Fix them, or set extra_body.google.safety_settings yourself."
        )
        raise ValueError(msg)
    if "safety_settings" in google:
        return params, {"source": "params", "setting": {"extra_body": {"google": {"safety_settings": google["safety_settings"]}}}}
    google["safety_settings"] = copy.deepcopy(VERTEX_GEMINI_SAFETY_DEFAULT)
    sent = {"source": "buttermilk_default", "setting": {"extra_body": {"google": {"safety_settings": copy.deepcopy(VERTEX_GEMINI_SAFETY_DEFAULT)}}}}
    return GenerationParams.model_validate({**params.request_options(), **extras}), sent


class ParsedResponse(BaseModel):
    """Non-destructive parsed fields extracted alongside untouched raw_response."""

    model_config = ConfigDict(extra="forbid")

    parsed_output: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    provider_model_id: str | None = None


def _render_user_content(
    record: Record,
    *,
    prompt_template: str | None,
    criterion: str | None,
) -> str | list[dict[str, Any]]:
    env = jinja2.Environment(undefined=jinja2.StrictUndefined, autoescape=False)
    context: dict[str, Any] = {
        "record": record,
        "record_id": record.record_id,
        "content": record.content,
        "metadata": record.metadata,
        "criterion": criterion,
    }
    if prompt_template is not None:
        rendered_text = env.from_string(prompt_template).render(**context)
        if isinstance(record.content, list):
            blocks: list[dict[str, Any]] = [{"type": "text", "text": rendered_text}]
            for part in record.content:
                if part.type == "image_ref" and part.uri:
                    blocks.append({"type": "image_url", "image_url": {"url": part.uri}})
            return blocks
        return rendered_text

    if isinstance(record.content, str):
        return record.content
    return [_part_to_openai_block(part) for part in record.content]


def _part_to_openai_block(part: ContentPart) -> dict[str, Any]:
    if part.type == "text":
        return {"type": "text", "text": part.text or ""}
    if part.type == "image_ref":
        return {"type": "image_url", "image_url": {"url": part.uri or ""}}
    return {"type": "text", "text": f"[chunk {part.start_offset}:{part.end_offset}] {part.text or ''}".strip()}


class ProviderError(Exception):
    """A 2xx body carrying an explicit error object; ``code`` is the platform's own code or type, if it sent one."""

    def __init__(self, error: Any) -> None:
        detail = error.get("message", error) if isinstance(error, dict) else error
        super().__init__(detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False))
        code = (error.get("code") if error.get("code") is not None else error.get("type")) if isinstance(error, dict) else None
        self.code = None if code is None else str(code)


class Refusal(Exception):  # noqa: N818 - recorded as error_class="refusal", not by its class name
    """The OpenAI format's own non-answer signals: finish_reason "content_filter", or a non-blank string message.refusal.

    ``signal`` names which: "content_filter" when the platform set that finish_reason (refusal text, if any, is kept
    in the message), otherwise "refusal". Partial content under a content filter is not an answer either.
    """

    def __init__(self, signal: str, platform_fields: str) -> None:
        super().__init__(platform_fields)
        self.signal = signal


class InvalidOutput(Exception):  # noqa: N818 - recorded as error_class="invalid_output", not by its class name
    """A valid chat completion whose content is missing, not JSON, or fails the output schema: the model's answer.

    ``cause`` is the underlying error; the message adds the finish_reason as sent, so truncation is visible.
    """

    def __init__(self, cause: Exception, platform_fields: str) -> None:
        super().__init__(f"{cause} ({platform_fields})")
        self.cause = cause


def _platform_fields(choice: dict[str, Any], message: dict[str, Any]) -> str:
    """The finish_reason and any refusal exactly as the platform sent them."""
    fields = {"finish_reason": choice.get("finish_reason")}
    if message.get("refusal"):
        fields["refusal"] = message["refusal"]
    return ", ".join(f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in fields.items())


def _first_choice_message(raw_response: dict[str, Any]) -> dict[str, Any]:
    """Return choices[0].message, raising if the 2xx body is an error, a non-answer, or not a chat completion."""
    if raw_response.get("error"):
        raise ProviderError(raw_response["error"])
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        msg = "Response JSON is missing non-empty 'choices'"
        raise ValueError(msg)
    first = choices[0]
    if not isinstance(first, dict):
        msg = "Response JSON choices[0] is not an object"
        raise ValueError(msg)
    if first.get("error"):
        raise ProviderError(first["error"])
    message = first.get("message")
    if message is None and first.get("finish_reason"):
        # e.g. a reasoning model that spent max_tokens before emitting any message: a real, empty completion.
        message = {}
    if not isinstance(message, dict):
        msg = "Response JSON choices[0] has neither a 'message' object nor a finish_reason"
        raise ValueError(msg)
    if first.get("finish_reason") == "error":  # the platform says generation failed: not an answer, so retried
        raise ProviderError(_platform_fields(first, message))
    refusal = message.get("refusal")
    if first.get("finish_reason") == "content_filter" or (isinstance(refusal, str) and refusal.strip()):
        signal = "content_filter" if first.get("finish_reason") == "content_filter" else "refusal"
        raise Refusal(signal, _platform_fields(first, message))
    return message


def _assistant_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
        return "".join(parts)
    msg = "Assistant message has no text content"
    raise ValueError(msg)


def _structured_output(choice: dict[str, Any], message: dict[str, Any], output_schema: dict[str, Any]) -> dict[str, Any]:
    """Decode and validate the answer; only a missing, undecodable or schema-failing answer is InvalidOutput."""
    try:
        candidate = json.loads(_assistant_text(message))
        if not isinstance(candidate, dict):
            msg = "Structured response must decode to a JSON object"
            raise ValueError(msg)
        jsonschema.validators.validator_for(output_schema)(output_schema).validate(candidate)
    except (ValueError, jsonschema.ValidationError) as exc:  # json.JSONDecodeError is a ValueError
        raise InvalidOutput(exc, _platform_fields(choice, message)) from exc
    return candidate


class OpenAIAdapter:
    """Thin OpenAI-compatible HTTP adapter with OpenRouter defaults and prefix-cache gating."""

    def __init__(
        self,
        endpoint: LLMEndpoint,
        *,
        params: GenerationParams,
        provider: OpenRouterProviderConfig | None = None,
        reference_fields: Sequence[str] = (),
        cache_token_floor: int = 1024,
    ) -> None:
        self.endpoint = endpoint
        self.base_url = endpoint.base_url.rstrip("/")
        # The URL requests actually go to decides whether OpenRouter-only fields apply.
        self.target_url = endpoint.chat_url if endpoint.chat_url is not None else chat_completions_url(self.base_url)
        self.on_openrouter = is_openrouter_url(self.target_url)
        self.params = params
        self.provider = provider if self.on_openrouter else None
        self.reference_fields = tuple(reference_fields)
        self.cache_token_floor = cache_token_floor
        self.options = self._own_options()
        # A params key must never silently replace something buttermilk also sends: refuse the clash at setup.
        clashes = sorted(set(self.options) & set(params.model_extra or {}))
        if clashes:
            msg = (
                f"Endpoint {endpoint.id!r}: params {clashes} would replace what buttermilk sends for "
                f"{', '.join(repr(k) for k in clashes)} (from the provider or reasoning_effort settings). Set it in one place only."
            )
            raise ValueError(msg)

    def _own_options(self) -> dict[str, Any]:
        """The request options buttermilk itself sends for this endpoint (everything but model, messages and response_format)."""
        options: dict[str, Any] = {"temperature": self.params.temperature, "max_tokens": self.params.max_tokens}
        if self.params.top_p is not None:
            options["top_p"] = self.params.top_p
        if self.params.seed is not None:
            options["seed"] = self.params.seed
        provider_dump = self.provider.model_dump(exclude_none=True) if self.provider is not None else {}
        if provider_dump:
            options["provider"] = provider_dump
        if self.params.reasoning_effort is not None:
            # OpenRouter's documented form is reasoning.effort; OpenAI and Vertex take top-level reasoning_effort.
            if self.on_openrouter:
                options["reasoning"] = {"effort": self.params.reasoning_effort}
            else:
                options["reasoning_effort"] = self.params.reasoning_effort
        return options

    def chat_completions_url(self) -> str:
        """Return the chat completions URL: chat_url verbatim, else {base_url}/chat/completions (query string last)."""
        return self.target_url

    def supports_anthropic_cache_control(self, system_block: str) -> bool:
        """Gate Anthropic cache_control breakpoints by model/route capability and token floor."""
        if not system_block:
            return False
        model_lower = self.endpoint.model.lower()
        is_anthropic_model = "anthropic/" in model_lower or "claude" in model_lower
        supports_route = self.on_openrouter or "anthropic.com" in self.target_url.lower()
        approx_tokens = len(system_block) // 4
        return is_anthropic_model and supports_route and approx_tokens >= self.cache_token_floor

    def build_messages(
        self,
        record: Record,
        *,
        system_block: str = "",
        prompt_template: str | None = None,
        criterion: str | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble deterministic leading system block before per-record user turn."""
        assert_no_reference_fields(record, self.reference_fields)
        messages: list[dict[str, Any]] = []
        if system_block:
            if self.supports_anthropic_cache_control(system_block):
                messages.append(
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": system_block,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
                )
            else:
                messages.append({"role": "system", "content": system_block})

        user_content = _render_user_content(record, prompt_template=prompt_template, criterion=criterion)
        messages.append({"role": "user", "content": user_content})
        return messages

    def build_payload(
        self,
        record: Record,
        manifest: RunManifest,
        *,
        system_block: str = "",
        prompt_template: str | None = None,
        criterion: str | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build OpenAI-compatible request payload with gated OpenRouter fields."""
        _ = manifest
        messages = self.build_messages(
            record,
            system_block=system_block,
            prompt_template=prompt_template,
            criterion=criterion,
        )
        # Every other key in params goes in as written; clashes with self.options were refused at setup.
        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            **copy.deepcopy(self.options),
            **copy.deepcopy(self.params.model_extra or {}),
        }
        if output_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "observation_output",
                    "strict": True,
                    "schema": output_schema,
                },
            }
        return payload

    def parse_response(
        self,
        raw_response: dict[str, Any],
        *,
        output_schema: dict[str, Any] | None = None,
    ) -> ParsedResponse:
        """Validate optional structured output and extract usage without mutating raw_response."""
        message = _first_choice_message(raw_response)
        raw_model = raw_response.get("model")
        provider_model_id = raw_model if isinstance(raw_model, str) and raw_model else self.endpoint.model

        raw_usage = raw_response.get("usage")
        usage = copy.deepcopy(raw_usage) if isinstance(raw_usage, dict) else None

        parsed_output: dict[str, Any] | None = None
        if output_schema is not None:
            parsed_output = _structured_output(raw_response["choices"][0], message, output_schema)

        return ParsedResponse(
            parsed_output=parsed_output,
            usage=usage,
            provider_model_id=provider_model_id,
        )
