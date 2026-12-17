# SPDX-License-Identifier: GPL-3.0-or-later
"""Token classes and costs on observations, priced from genai-prices, over the wire (httpx.MockTransport).

Prices come from a fake genai-prices feed served at the network boundary (``httpx2.get``), so the numbers here do
not depend on the library's bundled data. No test reaches the real price service or any provider.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Observation, Record

pytestmark = pytest.mark.anyio

VERTEX = "https://aiplatform.googleapis.com/v1/projects/proj/locations/global/endpoints/openapi"
VERTEX_RAW = "https://us-central1-aiplatform.googleapis.com/v1/projects/proj/locations/us-central1/publishers/vendor/models/model-b:rawPredict"
OPENROUTER = "https://openrouter.ai/api/v1"
FAST = BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=3)

# A genai-prices feed (v2 provider array) with round, known prices; model ids are generic placeholders.
FEED = [
    {
        "id": "google",
        "name": "Google",
        "api_pattern": r"https://([^/?#]*\.)?googleapis\.com(?:[:/?#]|$)",
        "models": [
            {"id": "model-a", "match": {"equals": "model-a"}, "prices": {"input_mtok": "1.50", "cache_read_mtok": "0.075", "output_mtok": "7.50"}},
            {"id": "model-b", "match": {"equals": "model-b"}, "prices": {"input_mtok": "0.10", "output_mtok": "0.30"}},
        ],
    },
    {
        "id": "openrouter",
        "name": "OpenRouter",
        "api_pattern": r"https://(api\.)?openrouter\.ai",
        "models": [{"id": "vendor/model-c", "match": {"equals": "vendor/model-c"}, "prices": {"input_mtok": "3", "output_mtok": "15"}}],
    },
    {
        # Matches loosely, as many real entries do: anything starting "model-d" (or containing "model-e").
        "id": "vendor",
        "name": "Vendor",
        "api_pattern": r"https://api\.vendor\.example",
        "models": [
            {"id": "model-d", "match": {"starts_with": "model-d"}, "prices": {"input_mtok": "2", "output_mtok": "8"}},
            {"id": "model-e-1", "match": {"or": [{"equals": "model-e"}, {"contains": "model-e"}]}, "prices": {"input_mtok": "1", "output_mtok": "1"}},
        ],
    },
]

GEMINI_USAGE = {
    "prompt_tokens": 1200,
    "completion_tokens": 150,
    "total_tokens": 1950,
    "completion_tokens_details": {"reasoning_tokens": 600},
    "prompt_tokens_details": {"cached_tokens": 1024},
    "extra_properties": {"google": {"traffic_type": "ON_DEMAND"}},
}
# (1200-1024)*1.50 + 1024*0.075 = 340.8 ; (150+600)*7.50 = 5625 ; per million tokens
GEMINI_COST = (Decimal("0.0003408"), Decimal("0.005625"), Decimal("0.0059658"))


@pytest.fixture
def price_feed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve FEED as the genai-prices download; yields the URLs requested."""
    fetched: list[str] = []

    def fake_get(url: str, **_: Any) -> httpx2.Response:
        fetched.append(str(url))
        return httpx2.Response(200, json=FEED, request=httpx2.Request("GET", url))

    monkeypatch.setattr(httpx2, "get", fake_get)
    return fetched


def _completion(
    usage: dict[str, Any] | None, *, model: str = "model-a", finish_reason: str = "stop", content: str | None = "ok", **extra: Any
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "x",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content, **extra}}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def _endpoint(**kwargs: Any) -> LLMEndpoint:
    defaults: dict[str, Any] = {
        "id": "ep",
        "model": "model-a",
        "base_url": VERTEX,
        "params": GenerationParams(temperature=0.0, max_tokens=64),
        "backoff": FAST,
    }
    return LLMEndpoint(**{**defaults, **kwargs})


Handler = Callable[[httpx.Request], httpx.Response]


def _replies(*items: dict[str, Any] | tuple[int, dict[str, Any]] | Exception) -> Handler:
    queue = list(items)

    def handler(request: httpx.Request) -> httpx.Response:
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        status, body = item if isinstance(item, tuple) else (200, item)
        return httpx.Response(status, json=body)

    return handler


async def _run(
    tmp_path: Path, handler: Handler, endpoint: LLMEndpoint | None = None, **kwargs: Any
) -> tuple[buttermilk.CollectResult, list[Observation]]:
    res = await buttermilk.collect(
        records=[Record(record_id="r1", content="Hello")],
        endpoints=[endpoint or _endpoint()],
        sink=tmp_path / "obs.jsonl",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )
    return res, buttermilk.ObservationSink(tmp_path / "obs.jsonl").read_observations_sync()


async def test_vertex_gemini_counts_and_cost_use_the_feed_prices(tmp_path: Path, price_feed: list[str]) -> None:
    body = _completion(GEMINI_USAGE)
    res, (obs,) = await _run(tmp_path, _replies(body))
    assert price_feed, "a live run refreshes prices once at the start"
    assert obs.usage == GEMINI_USAGE  # verbatim
    assert obs.raw_response == body
    assert obs.tokens == {"input_tokens": 1200, "cache_read_tokens": 1024, "output_tokens": 750, "output_reasoning_tokens": 600, "total_tokens": 1950}
    assert obs.cost is not None
    assert (obs.cost.input_usd, obs.cost.output_usd, obs.cost.total_usd) == GEMINI_COST
    assert (obs.cost.source, obs.cost.reason) == ("calculated", None)
    assert res.cost_usd == GEMINI_COST[2]
    assert res.cost_unknown == 0

    # The manifest says which library, which price data and which unit prices produced the cost.
    assert res.manifest.prices is not None
    assert res.manifest.prices.library == "genai-prices"
    assert res.manifest.prices.data == "downloaded"
    ep = res.manifest.endpoints["ep"]
    assert ep.prices is not None
    assert (ep.prices.provider, ep.prices.model) == ("google", "model-a")
    assert ep.prices.unit_prices == {"input_mtok": "1.50", "cache_read_mtok": "0.075", "output_mtok": "7.50"}


async def test_cost_is_written_as_exact_decimal_strings(tmp_path: Path, price_feed: list[str]) -> None:
    await _run(tmp_path, _replies(_completion(GEMINI_USAGE)))
    (line,) = (tmp_path).glob("obs.*.jsonl")
    row = json.loads(line.read_text(encoding="utf-8"))
    assert row["cost"] == {"input_usd": "0.0003408", "output_usd": "0.005625", "total_usd": "0.0059658", "source": "calculated", "reason": None}
    assert row["tokens"]["output_reasoning_tokens"] == 600


async def test_vertex_partner_model_via_chat_url(tmp_path: Path, price_feed: list[str]) -> None:
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    ep = LLMEndpoint(id="ep", model="model-b", chat_url=VERTEX_RAW, params=GenerationParams(temperature=0.0, max_tokens=64), backoff=FAST)
    _, (obs,) = await _run(tmp_path, _replies(_completion(usage, model="model-b")), ep)
    assert obs.tokens == {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
    assert obs.cost is not None
    assert obs.cost.total_usd == Decimal("0.00013")


async def test_openrouter_reported_cost_is_the_total(tmp_path: Path, price_feed: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "total_tokens": 1200,
        "cost": 0.0061,
        "is_byok": False,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    ep = _endpoint(model="vendor/model-c", base_url=OPENROUTER)
    _, (obs,) = await _run(tmp_path, _replies(_completion(usage, model="vendor/model-c")), ep)
    assert obs.cost is not None
    assert (obs.cost.total_usd, obs.cost.source) == (Decimal("0.0061"), "reported")
    # Per-class figures still come from the library where it has the model.
    assert (obs.cost.input_usd, obs.cost.output_usd) == (Decimal("0.003"), Decimal("0.003"))


async def test_openrouter_byok_total_adds_the_upstream_charge_and_never_uses_the_fee_alone(
    tmp_path: Path, price_feed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    base = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "is_byok": True, "cost": 0.0005}
    ep = _endpoint(model="vendor/unknown-model", base_url=OPENROUTER)
    _, (obs,) = await _run(tmp_path, _replies(_completion({**base, "cost_details": {"upstream_inference_cost": 0.01}})), ep)
    assert obs.cost is not None
    assert (obs.cost.total_usd, obs.cost.source) == (Decimal("0.0105"), "reported")

    _, obs_rows = await _run(tmp_path / "b", _replies(_completion({**base, "cost_details": {"upstream_inference_cost": None}})), ep)
    cost = obs_rows[0].cost
    assert cost is not None
    # On BYOK, usage.cost is only OpenRouter's fee: it never stands in for the total.
    assert (cost.total_usd, cost.source) == (None, None)


async def test_content_filter_block_without_usage_has_unknown_cost(tmp_path: Path, price_feed: list[str]) -> None:
    blocked = _completion(None, finish_reason="content_filter", content=None, refusal="blocked by policy")
    res, (obs,) = await _run(tmp_path, _replies(blocked))
    assert obs.tokens is None
    assert obs.cost is not None
    assert (obs.cost.total_usd, obs.cost.reason) == (None, "no_usage")
    assert (res.cost_usd, res.cost_unknown) == (Decimal(0), 1)


async def test_truncated_and_failed_structured_output_are_still_costed(tmp_path: Path, price_feed: list[str]) -> None:
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    truncated = _completion(usage, model="model-b", finish_reason="length", content='{"label": "unfinish')
    ep = _endpoint(model="model-b")
    res, (obs,) = await _run(tmp_path, _replies(truncated), ep, output_schema={"type": "object"})
    assert obs.status == "error"
    assert obs.cost is not None
    assert obs.cost.total_usd == Decimal("0.00013")
    assert res.cost_unknown == 0


async def test_after_a_retry_cost_describes_the_saved_response(tmp_path: Path, price_feed: list[str]) -> None:
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    _, (obs,) = await _run(tmp_path, _replies((503, {"error": "overloaded"}), _completion(usage, model="model-b")), _endpoint(model="model-b"))
    assert obs.attempt == 2
    assert obs.cost is not None
    assert obs.cost.total_usd == Decimal("0.00013")


async def test_error_response_without_usage_has_unknown_cost(tmp_path: Path, price_feed: list[str]) -> None:
    res, (obs,) = await _run(tmp_path, _replies((400, {"error": "bad request"})))
    assert obs.status == "error"
    assert (obs.tokens, obs.cost) == (None, buttermilk.Cost(reason="no_usage"))
    assert res.cost_unknown == 1


async def test_usage_that_does_not_reconcile_has_unknown_cost(tmp_path: Path, price_feed: list[str]) -> None:
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 12}
    _, (obs,) = await _run(tmp_path, _replies(_completion(usage)))
    assert obs.usage == usage
    assert obs.cost is not None
    assert (obs.cost.total_usd, obs.cost.reason) == (None, "usage_inconsistent")


async def test_model_missing_from_price_data_is_null_with_a_warning(
    tmp_path: Path, price_feed: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    ep = _endpoint(model="model-a-lite")  # a similar name is never priced as model-a
    res, (obs,) = await _run(tmp_path, _replies(_completion(GEMINI_USAGE, model="model-a-lite")), ep)
    assert obs.tokens is not None
    assert obs.tokens["output_tokens"] == 750
    assert obs.cost is not None
    assert (obs.cost.total_usd, obs.cost.input_usd, obs.cost.reason) == (None, None, "price_not_found")
    assert res.manifest.endpoints["ep"].prices is None
    assert "price_not_found" in capsys.readouterr().err


async def test_inexact_library_match_is_priced_with_a_warning_naming_both_models(
    tmp_path: Path, price_feed: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    # The library's own rule (starts_with "model-d") prices "model-d-20250101" as model-d: kept, but never silent.
    ep = _endpoint(model="model-d-20250101", base_url="https://api.vendor.example/v1")
    res, (obs,) = await _run(tmp_path, _replies(_completion(GEMINI_USAGE, model="model-d-20250101")), ep)
    assert obs.cost is not None
    assert obs.cost.source == "calculated"
    prices = res.manifest.endpoints["ep"].prices
    assert prices is not None
    assert (prices.provider, prices.model) == ("vendor", "model-d")
    warnings = [json.loads(line) for line in capsys.readouterr().err.splitlines() if '"price_matched_inexactly"' in line]
    assert len(warnings) == 1
    assert (warnings[0]["model"], warnings[0]["priced_as"]) == ("model-d-20250101", "vendor/model-d")


async def test_exact_match_does_not_warn(tmp_path: Path, price_feed: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    await _run(tmp_path, _replies(_completion(GEMINI_USAGE)), _endpoint(model="model-a"))
    err = capsys.readouterr().err
    assert "price_matched_inexactly" not in err
    assert "price_not_found" not in err


async def test_publisher_prefixed_id_is_priced_as_that_publishers_model(tmp_path: Path, price_feed: list[str]) -> None:
    # Vertex AI and OpenRouter name models "<publisher>/<model>"; the price data lists "<model>" under the publisher.
    res, (obs,) = await _run(tmp_path, _replies(_completion(GEMINI_USAGE, model="google/model-a")), _endpoint(model="google/model-a"))
    assert obs.cost is not None
    assert (obs.cost.input_usd, obs.cost.output_usd, obs.cost.total_usd) == GEMINI_COST
    prices = res.manifest.endpoints["ep"].prices
    assert prices is not None
    assert (prices.provider, prices.model) == ("google", "model-a")


async def test_whole_id_is_tried_before_splitting(tmp_path: Path, price_feed: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    ep = _endpoint(model="vendor/model-c", base_url=OPENROUTER)
    res, _ = await _run(tmp_path, _replies(_completion({"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 1000})), ep)
    prices = res.manifest.endpoints["ep"].prices
    assert prices is not None
    assert (prices.provider, prices.model) == ("openrouter", "vendor/model-c")


@pytest.mark.parametrize(
    "model",
    [
        "google/model-a-lite",  # a suffix on a known model
        "google/model-z",  # a real publisher, an invented model
        "nopub/model-a",  # an unknown publisher
        "vendor/model-d-mini",  # the library's own rule (starts_with "model-d") would match this
        "vendor/new-model-e-x",  # ... and contains "model-e" this
        "google/model-a/extra",  # split on the first slash only: "model-a/extra" is not "model-a"
    ],
)
async def test_split_lookup_never_lends_another_models_price(tmp_path: Path, price_feed: list[str], model: str) -> None:
    res, (obs,) = await _run(tmp_path, _replies(_completion(GEMINI_USAGE, model=model)), _endpoint(model=model))
    assert obs.cost is not None
    assert (obs.cost.total_usd, obs.cost.reason) == (None, "price_not_found")
    assert res.manifest.endpoints["ep"].prices is None


async def test_split_lookup_accepts_an_exact_alias(tmp_path: Path, price_feed: list[str]) -> None:
    res, _ = await _run(tmp_path, _replies(_completion(GEMINI_USAGE, model="vendor/model-e")), _endpoint(model="vendor/model-e"))
    prices = res.manifest.endpoints["ep"].prices
    assert prices is not None
    assert (prices.provider, prices.model) == ("vendor", "model-e-1")


async def test_server_the_price_data_does_not_know_is_not_priced(tmp_path: Path, price_feed: list[str]) -> None:
    ep = _endpoint(model="model-a", base_url="http://localhost:8000/v1")
    _, (obs,) = await _run(tmp_path, _replies(_completion(GEMINI_USAGE, model="model-a")), ep)
    assert obs.cost is not None
    assert obs.cost.reason == "price_not_found"


async def test_dry_run_never_downloads_prices(tmp_path: Path, price_feed: list[str]) -> None:
    res = await buttermilk.collect(records=[Record(record_id="r1", content="x")], endpoints=[_endpoint()], sink=tmp_path / "o.jsonl", dry_run=True)
    assert price_feed == []
    assert res.manifest.prices is not None
    assert res.manifest.prices.data == "bundled"
    assert (res.cost_usd, res.cost_unknown) == (Decimal(0), 0)


async def test_failed_refresh_warns_and_uses_bundled_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken_get(url: str, **_: Any) -> httpx2.Response:
        msg = "no route"
        raise httpx2.ConnectError(msg)

    monkeypatch.setattr(httpx2, "get", broken_get)
    res, (obs,) = await _run(tmp_path, _replies(_completion(GEMINI_USAGE)))
    assert res.manifest.prices is not None
    assert res.manifest.prices.data == "bundled"
    assert "price_refresh_failed" in capsys.readouterr().err
    assert obs.tokens is not None


async def test_http_endpoint_rows_carry_no_tokens_or_cost(tmp_path: Path, price_feed: list[str]) -> None:
    async def lookup(record: Record, client: httpx.AsyncClient) -> dict[str, Any]:
        return {"id": record.record_id}

    res = await buttermilk.collect(
        records=[Record(record_id="r1", content="x")], endpoints=[buttermilk.http_endpoint(lookup)], sink=tmp_path / "o.jsonl"
    )
    (obs,) = res.read_observations()
    assert (obs.tokens, obs.cost) == (None, None)
    assert (res.cost_usd, res.cost_unknown) == (Decimal(0), 0)
