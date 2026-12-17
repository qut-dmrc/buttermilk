# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin Typer CLI entrypoint (`buttermilk`)."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from typing import Annotated

import anyio
import typer

from buttermilk.config import export_config_schema
from buttermilk.runner import collect

app = typer.Typer(name="buttermilk", no_args_is_help=True, help="Stateless observation-capture toolkit.")

EXIT_OK = 0
EXIT_FAILED = 1  # config, secret, schema or sink error: nothing (more) was collected
EXIT_ERROR_OBSERVATIONS = 2  # the run finished but recorded status="error" observations; re-run to backfill them
EXIT_INTERRUPTED = 130


def _sigterm_as_sigint(_signum: int, _frame: object) -> None:
    """Treat SIGTERM (Cloud Run, Kubernetes, `kill`) like Ctrl-C so completed observations are flushed before exit."""
    os.kill(os.getpid(), signal.SIGINT)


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
    """Run or dry-run an observation sweep from buttermilk.yaml.

    Exit codes: 0 success; 1 failed before or while collecting (nothing further written);
    2 finished but some observations have status="error" (re-run to backfill them); 130 interrupted.
    """
    signal.signal(signal.SIGTERM, _sigterm_as_sigint)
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
    except KeyboardInterrupt as exc:
        typer.echo("Interrupted: completed observations were flushed to the sink; re-run to resume.", err=True)
        raise typer.Exit(code=EXIT_INTERRUPTED) from exc
    except Exception as exc:
        typer.echo(f"Error: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=EXIT_FAILED) from exc

    typer.echo(
        f"run_id={result.manifest.run_id} dry_run={result.dry_run} "
        f"pending={result.pending_count} skipped={result.skipped_backfill} "
        f"ok={result.ok_count} error={result.error_count} sink={result.sink_uri}"
    )
    if result.error_count:
        how = "re-run without --no-backfill" if not backfill else "re-run the same command"
        typer.echo(f"{result.error_count} observation(s) recorded status=error; {how} to retry only those cells.", err=True)
        raise typer.Exit(code=EXIT_ERROR_OBSERVATIONS)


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
