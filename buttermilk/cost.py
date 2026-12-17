# SPDX-License-Identifier: GPL-3.0-or-later
"""Token counts and costs for LLM observations, from the genai-prices library.

genai-prices reads the usage object, finds the provider and model, keeps prices current and does the arithmetic.
Buttermilk adds two things it does not do:

- **Billed output = total_tokens - prompt_tokens** when the usage reports a total. Providers disagree on whether
  ``completion_tokens`` includes reasoning (Gemini on Vertex AI leaves it out; OpenAI-style providers put it in);
  the total minus the prompt is the billed output either way.
- **The provider's own figure** (OpenRouter's ``usage.cost``) is the total when present.

Counts and cost describe the response that was saved (the final attempt); earlier attempts of a retried call are
not included.

Unknown is ``None`` with a reason, never 0. A calculated cost is tokens x the library's list prices, not an invoice.
"""

from __future__ import annotations

import importlib.metadata
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

from genai_prices import Usage
from genai_prices.data_snapshot import DataSnapshot, get_snapshot
from genai_prices.types import ClauseEquals, ClauseOr, ModelInfo, ModelPrice, Provider
from genai_prices.update_prices import UpdatePrices
from pydantic import BaseModel, ConfigDict, PlainSerializer
from pydantic_core import to_jsonable_python

from buttermilk.telemetry import get_logger

# Exact decimal strings in JSON: no float rounding, no exponent notation.
Usd = Annotated[Decimal, PlainSerializer(lambda value: format(value.normalize(), "f"), return_type=str, when_used="json")]


class Cost(BaseModel):
    """USD cost of one observation. ``total_usd`` is ``None`` when unknown, with a short ``reason``.

    ``source``: ``reported`` (the provider's own figure) or ``calculated`` (tokens x the library's prices).
    ``input_usd`` and ``output_usd`` are the library's split of a calculated price.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_usd: Usd | None = None
    output_usd: Usd | None = None
    total_usd: Usd | None = None
    source: Literal["reported", "calculated"] | None = None
    reason: str | None = None


class PriceData(BaseModel):
    """The price library and data a run used (``RunManifest.prices``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    library: Literal["genai-prices"] = "genai-prices"
    version: str
    data: Literal["bundled", "downloaded"]
    fetched_at: datetime | None = None


class EndpointPrices(BaseModel):
    """The library's provider, model and unit prices an endpoint was priced with (``ResolvedEndpoint.prices``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    unit_prices: dict[str, Any]


@dataclass(frozen=True)
class ModelPricing:
    """Prices resolved once per endpoint at run start, so every row uses exactly what the manifest records."""

    prices: EndpointPrices
    model_price: ModelPrice
    exact: bool  # False when the library matched the configured id only through a prefix, substring or regex rule


REFRESH_LIMIT_S = 10.0


def _fetch() -> DataSnapshot | str:
    try:
        return UpdatePrices().fetch() or "no price data returned"
    except Exception as exc:  # any failure means: keep the bundled prices
        return f"{type(exc).__name__}: {exc}"


def load_price_data(*, refresh: bool) -> tuple[DataSnapshot, PriceData, str | None]:
    """Return the price data to use, a description of it, and why a requested download failed (if it did)."""
    version = importlib.metadata.version("genai-prices")
    failure: str | None = None
    if refresh:
        result: list[Any] = []
        # The library's timeouts are per read, so a trickling server could hold the start indefinitely.
        worker = threading.Thread(target=lambda: result.append(_fetch()), daemon=True)
        worker.start()
        worker.join(REFRESH_LIMIT_S)
        fetched = result[0] if result else f"no price data within {REFRESH_LIMIT_S}s"
        if isinstance(fetched, DataSnapshot):
            return fetched, PriceData(version=version, data="downloaded", fetched_at=datetime.now(tz=UTC)), None
        failure = fetched
    snapshot = get_snapshot()
    return snapshot, PriceData(version=version, data="downloaded" if snapshot.from_auto_update else "bundled"), failure


def _exact(info: ModelInfo, ref: str) -> bool:
    """Whether ``ref`` is the library's id for the model or an alias it declares (``equals``), not a looser rule."""
    ref = ref.lower()
    clauses = info.match.or_ if isinstance(info.match, ClauseOr) else [info.match]
    return info.id.lower() == ref or any(isinstance(c, ClauseEquals) and c.equals.lower() == ref for c in clauses)


def _find(snapshot: DataSnapshot, model: str, url: str) -> tuple[Provider, ModelInfo] | None:
    """The library's match for the whole id at ``url``; failing that, for ``publisher/model`` as that publisher's model.

    The first lookup keeps the library's own rules (dated snapshots usually match only through them). The second
    is accepted only if the library names that exact model, so an id it does not list never borrows another
    model's price.
    """
    try:
        return snapshot.find_provider_model(model, None, None, url)
    except LookupError:
        pass
    publisher, _, name = model.lower().partition("/")
    if not (publisher and name):
        return None
    try:
        provider, info = snapshot.find_provider_model(name, None, publisher, None)
    except LookupError:
        return None
    return (provider, info) if _exact(info, name) else None


def resolve_pricing(snapshot: DataSnapshot, model: str, url: str, at: datetime) -> ModelPricing | None:
    """The library's prices for ``model`` (at the provider ``url`` identifies, or its publisher), or None."""
    found = _find(snapshot, model, url)
    if found is None:
        return None
    provider, info = found
    model_price = info.get_prices(at)
    unit_prices = {k: to_jsonable_python(v) for k, v in vars(model_price).items() if not k.startswith("_") and v is not None}
    exact = _exact(info, model) or _exact(info, model.partition("/")[2])  # the split lookup only accepts exact
    return ModelPricing(EndpointPrices(provider=provider.id, model=info.id, unit_prices=unit_prices), model_price, exact)


def count_tokens(usage: Mapping[str, Any]) -> tuple[Usage | None, str | None]:
    """Read an OpenAI chat-completions ``usage`` object with the library; return (usage, problem).

    When ``total_tokens`` is reported, billed output is set to ``total_tokens - prompt_tokens``; a total below
    prompt + completion cannot be right, so it is a problem rather than a guess.
    """
    try:
        extracted = get_snapshot().extract_usage({"usage": dict(usage)}, provider_id="openai", api_flavor="chat").usage
    except ValueError:
        return None, "usage_unreadable"
    total = usage.get("total_tokens")
    if isinstance(total, int) and not isinstance(total, bool):
        billed_output = total - extracted.input_tokens
        if billed_output < extracted.output_tokens:
            return extracted, "usage_inconsistent"
        extracted.output_tokens = billed_output
    return extracted, None


def tokens_record(usage: Usage, total: Any) -> dict[str, Any]:
    """The library's token counts (its own names), plus the provider's total when reported."""
    counts: dict[str, Any] = {key: value for key, value in vars(usage).items() if not key.startswith("_")}
    if isinstance(total, int) and not isinstance(total, bool):
        counts["total_tokens"] = total
    return counts


def _decimal(value: Any) -> Decimal | None:
    """A reported amount, or None if it is not a finite, non-negative number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return Decimal(repr(value))  # the shortest spelling of the decoded JSON number, so no float noise is added


def _reported_cost(usage: Mapping[str, Any]) -> Decimal | None:
    """OpenRouter's ``usage.cost`` (USD). On BYOK it is only OpenRouter's fee, so the upstream charge is added."""
    cost = _decimal(usage.get("cost"))
    if cost is None or usage.get("is_byok") is not True:
        return cost
    details = usage.get("cost_details")
    upstream = _decimal(details.get("upstream_inference_cost")) if isinstance(details, dict) else None
    return cost + upstream if upstream is not None else None


def observation_cost(usage: Mapping[str, Any] | None, pricing: ModelPricing | None) -> dict[str, Any]:
    """``tokens`` and ``cost`` for an LLM observation; a failure here gives null with a reason, never a lost row."""
    try:
        return _observation_cost(usage, pricing)
    except Exception as exc:
        get_logger().warning("cost_failed", error=f"{type(exc).__name__}: {exc}", detail="tokens and cost recorded as null")
        return {"tokens": None, "cost": Cost(reason="cost_failed")}


def _observation_cost(usage: Mapping[str, Any] | None, pricing: ModelPricing | None) -> dict[str, Any]:
    if usage is None:
        return {"tokens": None, "cost": Cost(reason="no_usage")}
    counted, problem = count_tokens(usage)
    tokens = tokens_record(counted, usage.get("total_tokens")) if counted is not None else None
    if (reported := _reported_cost(usage)) is not None:  # the platform's total; list-price parts would not add up to it
        return {"tokens": tokens, "cost": Cost(total_usd=reported, source="reported")}
    if problem or counted is None or pricing is None:
        return {"tokens": tokens, "cost": Cost(reason=problem or "price_not_found")}
    try:
        price = pricing.model_price.calc_price(counted)
    except ValueError:
        return {"tokens": tokens, "cost": Cost(reason="usage_unpriceable")}
    cost = Cost(input_usd=price["input_price"], output_usd=price["output_price"], total_usd=price["total_price"], source="calculated")
    return {"tokens": tokens, "cost": cost}
