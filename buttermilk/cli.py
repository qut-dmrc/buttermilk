# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin Typer CLI entrypoint (`buttermilk`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import anyio
import typer

from buttermilk.config import export_config_schema
from buttermilk.runner import collect

app = typer.Typer(name="buttermilk", no_args_is_help=True, help="Stateless observation-capture toolkit.")


@app.command("collect")
def collect_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to buttermilk.yaml")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Validate config, stripping, and backfill without network calls.")] = False,
    smoke: Annotated[int | None, typer.Option("--smoke", help="Slice corpus to the first N records.")] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Maximum records to load.")] = None,
    shard_index: Annotated[int, typer.Option("--shard-index", help="Zero-based shard index.")] = 0,
    shard_count: Annotated[int, typer.Option("--shard-count", help="Total shard count.")] = 1,
    backfill: Annotated[bool, typer.Option("--backfill/--no-backfill", help="Skip existing ok cells.")] = True,
) -> None:
    """Run or dry-run an observation sweep from buttermilk.yaml."""
    try:
        result = anyio.run(
            lambda: collect(
                config,
                backfill=backfill,
                dry_run=dry_run,
                smoke=smoke,
                limit=limit,
                shard_index=shard_index,
                shard_count=shard_count,
            )
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"run_id={result.manifest.run_id} dry_run={result.dry_run} "
        f"pending={result.pending_count} skipped={result.skipped_backfill} "
        f"ok={result.ok_count} error={result.error_count} sink={result.sink_uri}"
    )


@app.command("schema")
def schema_cmd(
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Destination path for Draft 2020-12 JSON Schema.")] = None,
) -> None:
    """Export Draft 2020-12 JSON Schema for CollectConfig."""
    schema = export_config_schema(output)
    if output is None:
        typer.echo(json.dumps(schema, indent=2))
    else:
        typer.echo(f"Wrote Draft 2020-12 schema to {output}")
