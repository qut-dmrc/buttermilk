# SPDX-License-Identifier: GPL-3.0-or-later
"""Rows are split on "\\n" only: text with other line separators (PDFs, scraped pages) round-trips and resumes."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import buttermilk
from buttermilk import GenerationParams, LLMEndpoint, ObservationSink
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio

# Unicode line and paragraph separators and NEL stay raw inside JSON strings; the control characters are escaped.
SEPARATORS = "\u2028|\u2029|\u0085|\x0b|\x0c|\x1c|\r"
TEXTS = {"r1": f"Para one.\u2028Para two. {SEPARATORS}", "r2": f"NEL\u0085here {SEPARATORS}"}


@pytest.mark.parametrize("suffix", ["", ".gz"])
async def test_separators_in_records_answers_and_request_bodies_round_trip_and_resume(tmp_path: Path, suffix: str) -> None:
    corpus = tmp_path / f"corpus.jsonl{suffix}"
    lines = "\n".join(json.dumps({"record_id": rid, "content": text}, ensure_ascii=False) for rid, text in TEXTS.items()) + "\n"
    assert "\u2028" in lines
    corpus.write_bytes(gzip.compress(lines.encode()) if suffix else lines.encode())
    sink = tmp_path / f"o.jsonl{suffix}"
    with serve(lambda _: Reply.json(chat_completion(f"answer {SEPARATORS}"))) as srv:
        ep = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, params=GenerationParams(temperature=0.0, max_tokens=8))
        await buttermilk.collect(corpus=str(corpus), endpoints=[ep], sink=sink)
        rows = ObservationSink(sink).read_observations_sync()
        assert {o.record_id: o.status for o in rows} == {"r1": "ok", "r2": "ok"}
        for obs in rows:
            body = (obs.requests or [])[0].body
            assert isinstance(body, dict)
            assert TEXTS[obs.record_id] in body["messages"][-1]["content"]
            assert isinstance(obs.raw_response, dict)
            assert obs.raw_response["choices"][0]["message"]["content"] == f"answer {SEPARATORS}"
        sent = len(srv.requests)
        result = await buttermilk.collect(corpus=str(corpus), endpoints=[ep], sink=sink)
    assert len(srv.requests) == sent  # resume reads every row back and finds nothing left to do
    assert result.skipped_backfill == 2
