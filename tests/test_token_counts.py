# SPDX-License-Identifier: GPL-3.0-or-later
"""Token counts come from genai-prices' reading of the usage object, with billed output = total - prompt."""

from __future__ import annotations

from typing import Any

import pytest

from buttermilk.cost import count_tokens, tokens_record


def _tokens(usage: dict[str, Any]) -> dict[str, Any]:
    counted, problem = count_tokens(usage)
    assert problem is None
    assert counted is not None
    return tokens_record(counted, usage.get("total_tokens"))


def test_reasoning_left_out_of_completion_tokens_is_still_billed_output() -> None:
    # Gemini on Vertex AI's OpenAI-compatible endpoint: reasoning appears only in total_tokens.
    usage = {
        "prompt_tokens": 1200,
        "completion_tokens": 150,
        "total_tokens": 1950,
        "completion_tokens_details": {"reasoning_tokens": 600},
        "prompt_tokens_details": {"cached_tokens": 1024},
        "extra_properties": {"google": {"traffic_type": "ON_DEMAND"}},
    }
    assert _tokens(usage) == {
        "input_tokens": 1200,
        "cache_read_tokens": 1024,
        "output_tokens": 750,
        "output_reasoning_tokens": 600,
        "total_tokens": 1950,
    }


def test_reasoning_inside_completion_tokens_is_not_counted_twice() -> None:
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "total_tokens": 1500,
        "prompt_tokens_details": {"cached_tokens": 200, "audio_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 300, "audio_tokens": 0},
    }
    tokens = _tokens(usage)
    assert (tokens["input_tokens"], tokens["cache_read_tokens"], tokens["output_tokens"], tokens["output_reasoning_tokens"]) == (1000, 200, 500, 300)


def test_usage_without_details_reports_only_what_it_has() -> None:
    assert _tokens({"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}) == {
        "input_tokens": 1000,
        "output_tokens": 100,
        "total_tokens": 1100,
    }


def test_cache_writes_are_kept() -> None:
    usage = {
        "prompt_tokens": 5000,
        "completion_tokens": 400,
        "total_tokens": 5400,
        "prompt_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 3000},
    }
    tokens = _tokens(usage)
    assert (tokens["cache_read_tokens"], tokens["cache_write_tokens"]) == (1000, 3000)


def test_without_a_total_completion_tokens_is_the_output() -> None:
    assert _tokens({"prompt_tokens": 10, "completion_tokens": 5}) == {"input_tokens": 10, "output_tokens": 5}


@pytest.mark.parametrize(
    ("usage", "problem"),
    [
        ({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 12}, "usage_inconsistent"),
        ({"completion_tokens": 5}, "usage_unreadable"),
        ({"prompt_tokens": -1, "completion_tokens": 5}, "usage_unreadable"),
    ],
)
def test_numbers_that_cannot_be_right_are_flagged(usage: dict[str, Any], problem: str) -> None:
    assert count_tokens(usage)[1] == problem
