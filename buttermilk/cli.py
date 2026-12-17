# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin Typer CLI entrypoint (`buttermilk`)."""

from __future__ import annotations

import json
import signal
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, TypeVar

import anyio
import typer

from buttermilk.config import export_config_schema
from buttermilk.runner import collect

app = typer.Typer(name="buttermilk", no_args_is_help=True, help="Stateless observation-capture toolkit.")

EXIT_OK = 0
EXIT_FAILED = 1  # config, secret, schema or sink error: nothing (more) was collected
EXIT_ERROR_OBSERVATIONS = 2  # the run finished but recorded status="error" observations; re-run to backfill them
EXIT_INTERRUPTED = 130  # SIGINT (Ctrl-C): 128 + 2
EXIT_TERMINATED = 143  # SIGTERM (Cloud Run, Kubernetes, `kill`): 128 + 15

_T = TypeVar("_T")


async def _cancel_on_sigterm(run: Callable[[], Awaitable[_T]]) -> tuple[_T | None, bool]:
    """Run ``run`` and cancel it on SIGTERM, so the runner's shielded flush persists completed observations.

    Handling SIGTERM directly (rather than re-raising it as SIGINT) keeps it working when SIGINT is inherited as
    ignored, as it is for `buttermilk collect ... &` in a non-interactive shell script.
    """
    result: _T | None = None
    terminated = False
    async with anyio.create_task_group() as tg:

        async def _watch() -> None:
            nonlocal terminated
            with anyio.open_signal_receiver(signal.SIGTERM) as received:
                async for _ in received:
                    terminated = True
                    tg.cancel_scope.cancel()
                    return

        tg.start_soon(_watch)
        result = await run()
        tg.cancel_scope.cancel()
    return result, terminated


def _describe_failure(exc: BaseException) -> list[str]:
    """Name every underlying error, unwrapping task-group exception groups that would otherwise hide the cause."""
    if isinstance(exc, BaseExceptionGroup):
        return [line for sub in exc.exceptions for line in _describe_failure(sub)]
    return [f"{type(exc).__name__}: {exc}"]


@app.command("collect")
def collect_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to buttermilk.yaml")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate config, stripping, and backfill without calling endpoints (auth: google fetches a token).")
    ] = False,
    smoke: Annotated[int | None, typer.Option("--smoke", help="Slice corpus to the first N records.")] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Maximum records to load.")] = None,
    shard_index: Annotated[int, typer.Option("--shard-index", help="Zero-based shard index.")] = 0,
    shard_count: Annotated[int, typer.Option("--shard-count", help="Total shard count.")] = 1,
    backfill: Annotated[bool, typer.Option("--backfill/--no-backfill", help="Skip existing ok cells.")] = True,
) -> None:
    """Run or dry-run an observation sweep from buttermilk.yaml.

    Exit codes: 0 success; 1 failed before or while collecting (nothing further written);
    2 finished but some observations have status="error" other than refusals and invalid_output (re-run to backfill them);
    130 interrupted by SIGINT; 143 terminated by SIGTERM (completed observations are flushed in both cases).
    """
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        result, terminated = anyio.run(
            _cancel_on_sigterm,
            lambda: collect(
                config,
                backfill=backfill,
                dry_run=dry_run,
                smoke=smoke,
                limit=limit,
                shard_index=shard_index,
                shard_count=shard_count,
            ),
        )
    except KeyboardInterrupt as exc:
        typer.echo("Interrupted (SIGINT): completed observations were flushed to the sink; re-run to resume.", err=True)
        raise typer.Exit(code=EXIT_INTERRUPTED) from exc
    except Exception as exc:
        for line in _describe_failure(exc):
            typer.echo(f"Error: {line}", err=True)
        raise typer.Exit(code=EXIT_FAILED) from exc
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
    if terminated or result is None:
        typer.echo("Interrupted (SIGTERM): completed observations were flushed to the sink; re-run to resume.", err=True)
        raise typer.Exit(code=EXIT_TERMINATED)

    typer.echo(
        f"run_id={result.manifest.run_id} dry_run={result.dry_run} "
        f"pending={result.pending_count} skipped={result.skipped_backfill} "
        f"ok={result.ok_count} refusal={result.refusal_count} invalid_output={result.invalid_output_count} error={result.error_count} "
        f"cost_usd={'unknown' if result.cost_usd is None else format(result.cost_usd.normalize(), 'f')} "
        f"cost_unknown={result.cost_unknown} sink={result.sink_uri}"
    )
    if result.invalid_output_count:
        typer.echo(
            f"{result.invalid_output_count} answer(s) were truncated, not JSON, or failed the output schema (invalid_output; "
            "error_message shows the finish_reason). They count as done, so a re-run will not ask again. To collect them again, "
            "run with --no-backfill, after changing settings such as max_tokens if needed (this re-collects every cell).",
            err=True,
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
