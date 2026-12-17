# SPDX-License-Identifier: GPL-3.0-or-later
"""reference_fields must never reach the wire or a rendered prompt, at any depth or through any template path."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from buttermilk.schemas import strip_reference_fields
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio

GOLD = "GOLDLABEL_7f3a"
GOLD_NESTED = "GOLDNESTED_91c2"
GOLD_DEEP = "GOLDDEEP_55e0"


def _rows() -> list[dict[str, Any]]:
    return [
        {
            "record_id": f"r{i}",
            "content": f"text {i}",
            "ground_truth": f"{GOLD}_{i}",
            "speaker": f"speaker {i}",
            "annotations": {"ground_truth": f"{GOLD_NESTED}_{i}", "notes": "keep me", "panel": [{"ground_truth": f"{GOLD_DEEP}_{i}", "coder": "c1"}]},
        }
        for i in range(3)
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _endpoint(base_url: str) -> LLMEndpoint:
    return LLMEndpoint(
        id="model_alias",
        model="vendor/model_alias",
        base_url=base_url,
        params=GenerationParams(temperature=0.0, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.01, max_delay_s=0.02, max_attempts=1),
    )


def _assert_no_gold(blobs: list[bytes]) -> None:
    for blob in blobs:
        text = blob.decode("utf-8")
        for marker in (GOLD, GOLD_NESTED, GOLD_DEEP, "ground_truth"):
            assert marker not in text, f"reference data {marker!r} reached the wire: {text[:300]}"


async def test_nested_reference_fields_never_reach_wire_even_when_template_dumps_everything(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "corpus.jsonl", _rows())
    template = "R={{ record }}\nM={{ metadata }}\nA={{ metadata.annotations }}\nC={{ content }}\nID={{ record_id }}"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res = await buttermilk.collect(
            corpus=str(corpus),
            endpoints=[_endpoint(srv.base_url)],
            sink=tmp_path / "obs.jsonl",
            reference_fields=["ground_truth"],
            system_prompt="You are a careful coder.",
            prompts=[template],
        )
        bodies = [r.body for r in srv.requests]
    assert res.ok_count == 3
    assert len(bodies) == 3
    _assert_no_gold(bodies)
    # The non-reference siblings are still there, so stripping is surgical, not wholesale.
    assert all(b"keep me" in b and b"speaker" in b and b"coder" in b for b in bodies)
    assert res.manifest.endpoints["model_alias"].reference_fields == ["ground_truth"]
    # Observations hash the stripped record, not the labelled one.
    obs = res.read_observations()
    labelled = buttermilk.load_records(str(corpus), reference_fields=[])
    assert {o.record_hash for o in obs}.isdisjoint({r.record_hash for r in labelled})


async def test_template_referencing_a_reference_field_fails_before_any_call(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "corpus.jsonl", _rows())
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        for template in (
            "{{ metadata.ground_truth }}",
            "{{ record.metadata['ground_truth'] }}",
            "{{ metadata.annotations.ground_truth }}",
            "{{ ground_truth }}",
        ):
            with pytest.raises(Exception, match="ground_truth"):
                await buttermilk.collect(
                    corpus=str(corpus),
                    endpoints=[_endpoint(srv.base_url)],
                    sink=tmp_path / "obs.jsonl",
                    reference_fields=["ground_truth"],
                    prompts=[template],
                )
        assert srv.requests == []
    assert not list(tmp_path.glob("obs*"))


async def test_csv_corpus_reference_column_is_stripped(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    with corpus.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "target", "label", "date"])
        writer.writeheader()
        writer.writerow({"id": "a", "target": "speech a", "label": GOLD, "date": "2020-01-01"})
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res = await buttermilk.collect(
            corpus=buttermilk.CorpusConfig(uri=str(corpus), id_field="id", content_field="target"),
            endpoints=[_endpoint(srv.base_url)],
            sink=tmp_path / "obs.jsonl",
            reference_fields=["label"],
            prompts=["{{ content }} {{ metadata }}"],
        )
        _assert_no_gold([r.body for r in srv.requests])
    assert res.ok_count == 1


def test_dict_content_with_nested_reference_field_is_rejected(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "c.jsonl", [{"record_id": "a", "content": {"text": "hi", "ground_truth": GOLD}}])
    with pytest.raises(ValueError, match="content"):
        buttermilk.load_records(str(corpus), reference_fields=["ground_truth"])


def test_unknown_reference_field_fails_loudly_instead_of_leaking(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "c.jsonl", _rows())
    with pytest.raises(ValueError, match="groundtruth"):
        buttermilk.load_records(str(corpus), reference_fields=["groundtruth"])


def test_dotted_reference_path_fails_loudly_instead_of_leaking(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "c.jsonl", [{"record_id": "a", "content": "hi", "ann": {"gold": GOLD}}])
    with pytest.raises(ValueError, match=r"ann\.gold"):
        buttermilk.load_records(str(corpus), reference_fields=["ann.gold"])


def test_reference_field_present_in_only_some_rows_is_accepted_and_stripped(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "c.jsonl", [{"record_id": "a", "content": "x", "gold": GOLD}, {"record_id": "b", "content": "y"}])
    records = buttermilk.load_records(str(corpus), reference_fields=["gold"])
    assert [r.metadata for r in records] == [{}, {}]


def test_multimodal_part_metadata_is_stripped(tmp_path: Path) -> None:
    corpus = _write_jsonl(
        tmp_path / "c.jsonl",
        [{"record_id": "a", "content": [{"type": "text", "text": "hi", "metadata": {"gold": GOLD, "page": 1}}]}],
    )
    (rec,) = buttermilk.load_records(str(corpus), reference_fields=["gold"])
    assert isinstance(rec.content, list)
    assert rec.content[0].metadata == {"page": 1}


async def test_http_endpoint_callable_never_sees_reference_fields(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "corpus.jsonl", _rows())
    seen: list[str] = []

    async def classify(rec: Record, client: httpx.AsyncClient) -> dict[str, Any]:
        seen.append(rec.model_dump_json())
        return {"score": 0.1}

    res = await buttermilk.collect(
        corpus=str(corpus),
        endpoints=[buttermilk.http_endpoint(classify, endpoint_kind="cots")],
        sink=tmp_path / "obs.jsonl",
        reference_fields=["ground_truth"],
    )
    assert res.ok_count == 3
    _assert_no_gold([s.encode() for s in seen])


@pytest.mark.parametrize("source", ["records", "corpus_default_id", "corpus_custom_id"])
async def test_id_field_listed_as_a_reference_field_is_rejected(tmp_path: Path, source: str) -> None:
    """The record id reaches the provider ({{ record_id }}) and every output, so it can never be a hidden label."""
    corpus = _write_jsonl(tmp_path / "c.jsonl", [{"doc": "a", "record_id": "a", "content": "x"}])
    kwargs: dict[str, Any]
    if source == "records":
        kwargs = {"records": [Record(record_id="a", content="x")], "reference_fields": ["record_id"]}
    elif source == "corpus_default_id":
        kwargs = {"corpus": str(corpus), "reference_fields": ["record_id"]}
    else:
        kwargs = {"corpus": buttermilk.CorpusConfig(uri=str(corpus), id_field="doc"), "reference_fields": ["doc"]}
    with pytest.raises(ValueError, match="id_field"):
        await buttermilk.collect(endpoints=[_endpoint("http://127.0.0.1:9")], sink=tmp_path / "o.jsonl", dry_run=True, **kwargs)
    with pytest.raises(ValueError, match="id_field"):
        strip_reference_fields({"doc": "a", "content": "x"}, ["doc"], id_field="doc")
