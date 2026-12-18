# SPDX-License-Identifier: GPL-3.0-or-later
"""Append-only fsspec JSONL/gzip observation sink and NULL-safe backfill key reader."""

from __future__ import annotations

import gzip
import json
import posixpath
import re
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import anyio
import fsspec
from pydantic import BaseModel, ConfigDict

from buttermilk.config import SinkConfig
from buttermilk.schemas import Observation, ObservationKey, RunManifest


class BackfillKeyFilter(BaseModel):
    """Optional filter narrowing backfill key scans."""

    model_config = ConfigDict(extra="forbid")

    endpoint_id: str | None = None
    model_alias: str | None = None


_TMP_MARKER = ".buttermilk-tmp-"


def _atomic_write_bytes(fs: Any, path: str, payload: bytes) -> None:
    """Write a complete object/file so readers never observe a partial part file.

    Object stores (s3, gcs, ...) only make an object visible once its upload completes, so a direct
    write is already atomic. Local filesystems are written to a hidden temporary name and renamed.
    """
    protocols = fs.protocol if isinstance(fs.protocol, tuple) else (fs.protocol,)
    if "file" in protocols or "local" in protocols:
        tmp_path = posixpath.join(posixpath.dirname(path), f"{_TMP_MARKER}{uuid.uuid4().hex}")
        with fs.open(tmp_path, "wb") as fh:
            fh.write(payload)
        fs.mv(tmp_path, path)
        return
    with fs.open(path, "wb") as fh:
        fh.write(payload)


class ObservationSink:
    """Append-only fsspec JSONL/gzip sink validating schema_version before atomic writes."""

    def __init__(self, sink: str | Path | SinkConfig) -> None:
        self.config = sink if isinstance(sink, SinkConfig) else SinkConfig(uri=str(sink))

    @property
    def uri(self) -> str:
        return self.config.uri

    def _storage_options(self) -> dict[str, Any]:
        opts: dict[str, Any] = dict(self.config.storage_options)
        endpoint_url = self.config.endpoint_url
        if not endpoint_url:
            return opts
        protocol = self.config.uri.split("://", 1)[0].lower() if "://" in self.config.uri else "file"
        if protocol in {"s3", "s3a"}:
            client_kwargs = dict(opts.get("client_kwargs", {}))
            client_kwargs.setdefault("endpoint_url", endpoint_url)
            opts["client_kwargs"] = client_kwargs
        elif protocol in {"gs", "gcs"}:
            opts.setdefault("endpoint_url", endpoint_url)
        else:
            # Silently ignoring endpoint_url would send data to the provider's default host instead.
            msg = f"SinkConfig.endpoint_url is supported for s3:// and gs:// sinks only, not {protocol}:// ({self.config.uri!r})"
            raise ValueError(msg)
        return opts

    def _fs_and_layout(self) -> tuple[Any, str, str | None, str]:
        fs, root_path = fsspec.core.url_to_fs(self.config.uri, **self._storage_options())
        lower = root_path.lower()
        if lower.endswith(".jsonl.gz"):
            base_dir = posixpath.dirname(root_path) or "."
            filename = posixpath.basename(root_path)
            stem = filename[: -len(".jsonl.gz")]
            return fs, base_dir, stem, ".jsonl.gz"
        if lower.endswith(".jsonl"):
            base_dir = posixpath.dirname(root_path) or "."
            filename = posixpath.basename(root_path)
            stem = filename[: -len(".jsonl")]
            return fs, base_dir, stem, ".jsonl"
        return fs, root_path.rstrip("/"), None, ".jsonl.gz"

    def _write_manifest_sync(self, manifest: RunManifest) -> str:
        RunManifest.model_validate(manifest.model_dump(mode="python"))
        fs, base_dir, _, _ = self._fs_and_layout()
        manifest_path = posixpath.join(base_dir, "manifests", f"manifest_{manifest.manifest_id}.json")
        fs.makedirs(posixpath.dirname(manifest_path), exist_ok=True)
        payload = manifest.model_dump_json(indent=2) + "\n"
        _atomic_write_bytes(fs, manifest_path, payload.encode("utf-8"))
        return manifest_path

    def read_manifest_sync(self, manifest_id: str) -> RunManifest:
        """Read and validate one persisted RunManifest by id."""
        fs, base_dir, _, _ = self._fs_and_layout()
        manifest_path = posixpath.join(base_dir, "manifests", f"manifest_{manifest_id}.json")
        with fs.open(manifest_path, "rb") as fh:
            return RunManifest.model_validate_json(fh.read())

    def _write_observations_sync(
        self,
        observations: Sequence[Observation],
        *,
        run_id: str | None,
        shard_index: int,
        part_index: int | None = None,
    ) -> str:
        if not observations:
            msg = "Cannot write empty observations batch"
            raise ValueError(msg)

        validated = [Observation.model_validate(obs.model_dump(mode="python")) for obs in observations]
        resolved_run_id = run_id or validated[0].run_id
        if not resolved_run_id or any(ch in resolved_run_id for ch in "./\\=") or resolved_run_id != resolved_run_id.strip():
            msg = f"run_id {resolved_run_id!r} must be non-empty and must not contain '.', '/', '\\' or '='"
            raise ValueError(msg)
        fs, base_dir, stem, ext = self._fs_and_layout()
        # The run's writer numbers its parts, so names cannot repeat within a run (run ids differ between runs); a
        # caller without a number gets a random one. Either way 8 hex digits, which older releases also read.
        uid = f"{part_index:08x}" if part_index is not None else uuid.uuid4().hex[:8]
        if stem is not None:
            part_path = posixpath.join(base_dir, f"{stem}.{resolved_run_id}.part-{shard_index:04d}-{uid}{ext}")
        else:
            part_path = posixpath.join(base_dir, "observations", f"run_id={resolved_run_id}", f"part-{shard_index:04d}-{uid}{ext}")

        fs.makedirs(posixpath.dirname(part_path), exist_ok=True)
        lines = "".join(obs.model_dump_json() + "\n" for obs in validated).encode("utf-8")
        payload = gzip.compress(lines, mtime=0) if ext.endswith(".gz") else lines
        if fs.exists(part_path):
            # A retried write of the same batch finds its own earlier, committed copy: nothing to do. Anything else
            # would overwrite paid-for results.
            if fs.cat_file(part_path) == payload:
                return part_path
            msg = f"Refusing to overwrite existing part file {part_path}"
            raise FileExistsError(msg)
        _atomic_write_bytes(fs, part_path, payload)
        return part_path

    def _candidate_part_paths(self, fs: Any, base_dir: str, stem: str | None) -> list[str]:
        """List the part files this sink wrote, by listing directories and matching names, never by glob pattern.

        A glob would read ``[``, ``*``, ``?`` or ``{`` in the sink's own path as wildcards, and find nothing (or the
        wrong files) where writes, which take the path literally, succeeded.
        """
        if stem is not None:
            # A stem sink "study.jsonl" must not pick up a sibling sink's parts such as "study.v2.<run>.part-...".
            wanted = re.compile(rf"^{re.escape(stem)}(\.[^./]+\.part-\d{{4}}-[0-9a-f]{{8}})?\.jsonl(\.gz)?$")
            listing = fs.ls(base_dir, detail=True)
        else:
            # A directory sink writes only under observations/run_id=<run>/; a corpus or other .jsonl beside it is not ours.
            wanted = re.compile(r"\.jsonl(\.gz)?$")
            parts_dir = posixpath.join(base_dir, "observations")
            listing = list(fs.find(parts_dir, detail=True).values()) if fs.exists(parts_dir) else []
        found: set[str] = set()
        for info in listing:
            path = info["name"]
            name = posixpath.basename(path)
            if name.startswith(_TMP_MARKER) or not wanted.search(name):
                continue
            if info["type"] == "file":
                found.add(path)
        return sorted(found)

    def read_observations_sync(
        self,
        *,
        status: Literal["ok", "error"] | None = None,
        run_id: str | None = None,
    ) -> list[Observation]:
        """Synchronously read and SemVer-validate all matching observations from the sink."""
        return list(self.iter_observations_sync(status=status, run_id=run_id))

    def iter_observations_sync(
        self,
        *,
        status: Literal["ok", "error"] | None = None,
        run_id: str | None = None,
    ) -> Iterator[Observation]:
        """Like ``read_observations_sync``, but yield rows one at a time so a caller need not hold them all."""
        fs, base_dir, stem, _ = self._fs_and_layout()
        if not fs.exists(base_dir):
            return
        for path in self._candidate_part_paths(fs, base_dir, stem):
            with fs.open(path, "rb") as fh:
                raw_bytes = fh.read()
            text = gzip.decompress(raw_bytes).decode("utf-8") if path.lower().endswith(".gz") else raw_bytes.decode("utf-8")
            for line in text.split("\n"):  # not splitlines(): JSON leaves U+2028, U+0085 etc. unescaped inside strings
                if not line.strip():
                    continue
                obs = Observation.model_validate(json.loads(line))
                if status is not None and obs.status != status:
                    continue
                if run_id is not None and obs.run_id != run_id:
                    continue
                yield obs

    def existing_keys_sync(self, query: BackfillKeyFilter | None = None) -> set[ObservationKey]:
        """Return NULL-safe backfill keys for existing done observations (Observation.is_done)."""
        keys: set[ObservationKey] = set()
        for obs in self.iter_observations_sync():
            if not obs.is_done:
                continue
            if query is not None:
                if query.endpoint_id is not None and obs.endpoint_id != query.endpoint_id:
                    continue
                if query.model_alias is not None and obs.model_alias != query.model_alias:
                    continue
            keys.add(obs.backfill_key)
        return keys

    async def write_manifest(self, manifest: RunManifest) -> str:
        """Persist immutable RunManifest JSON once."""
        return await anyio.to_thread.run_sync(self._write_manifest_sync, manifest)

    def read_manifests_sync(self) -> dict[str, RunManifest]:
        """Read and validate every RunManifest stored in the sink, keyed by manifest_id."""
        fs, base_dir, _, _ = self._fs_and_layout()
        manifests: dict[str, RunManifest] = {}
        manifests_dir = posixpath.join(base_dir, "manifests")
        listing = fs.ls(manifests_dir, detail=True) if fs.exists(manifests_dir) else []
        names = sorted(
            info["name"] for info in listing if info["type"] == "file" and re.fullmatch(r"manifest_.*\.json", posixpath.basename(info["name"]))
        )
        for path in names:
            with fs.open(path, "rb") as fh:
                manifest = RunManifest.model_validate_json(fh.read())
            manifests[manifest.manifest_id] = manifest
        return manifests

    async def read_manifest(self, manifest_id: str) -> RunManifest:
        """Read and validate one persisted RunManifest by id."""
        return await anyio.to_thread.run_sync(self.read_manifest_sync, manifest_id)

    async def write_observations(
        self,
        observations: Sequence[Observation],
        *,
        run_id: str | None = None,
        shard_index: int = 0,
        part_index: int | None = None,
    ) -> str:
        """Validate and write observations to a new immutable part file; rewriting the same rows to the same part is a no-op."""
        return await anyio.to_thread.run_sync(
            lambda: self._write_observations_sync(observations, run_id=run_id, shard_index=shard_index, part_index=part_index),
        )

    async def read_observations(
        self,
        *,
        status: Literal["ok", "error"] | None = None,
        run_id: str | None = None,
    ) -> list[Observation]:
        """Read and SemVer-validate stored observations."""
        return await anyio.to_thread.run_sync(
            lambda: self.read_observations_sync(status=status, run_id=run_id),
        )

    async def existing_keys(self, query: BackfillKeyFilter | None = None) -> set[ObservationKey]:
        """Return NULL-safe anti-join keys for existing valid observations."""
        return await anyio.to_thread.run_sync(self.existing_keys_sync, query)
