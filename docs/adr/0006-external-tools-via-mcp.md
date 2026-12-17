---
status: rejected
---

# Isolate External Corpora and Tools Behind an Optional MCP (2026-07-28) Client Boundary

## Context and Problem Statement

Buttermilk v1 embedded Zotero synchronization and PDF extraction (`pyzotero`, `libs/zotero.py`, `agents/rag/rag_zotero.py`), Selenium web scraping, Google Sheets export, and TMDB helpers directly inside the core package. That created core-versus-`dev` dependency inversions (`pyzotero` declared in `dev`, runtime failures requiring CI workarounds) and forced core updates whenever external APIs changed. How should v2.0 connect to external corpora and tools?

## Considered Options

- Keep Zotero, Selenium, Sheets, and corpus clients built into core `buttermilk`.
- Bind external tools through `pydantic-ai-slim[mcp]`.
- Connect external tools and bibliographic/corpus services strictly through an optional `[mcp]` extra supporting out-of-process Model Context Protocol (`2026-07-28` specification) servers over `stdio` or Streamable HTTP, delegating integrations such as Zotero to external MCP servers (e.g., `zotero-mcp`).
- Leave external corpora and tools out of Buttermilk entirely: a study fetches its corpus with whatever client it likes (an MCP client included) and hands Buttermilk records or a JSONL corpus.

## Decision Outcome

Rejected: the optional `[mcp]` extra. Chosen option: "Leave external corpora and tools out of Buttermilk entirely", because `collect()` never called an MCP server: the extra only pinned the `mcp` package and validated an `MCPServerConfig` that the run then refused to use. MCP clients are already maintained elsewhere, and a study that wants one can install and call it in its own corpus-preparation step.

### Consequences

- Good, because `pyzotero`, `selenium`, `gspread`, and `themoviedb` leave Buttermilk dependencies cleanly, removing CI env hacks such as dummy library IDs.
- Good, because Buttermilk drops a config model, an extra, a CI job and a test that existed only to say MCP was not used.
- Bad, because a study that wants Zotero or other external tools must wire its own client before calling `collect()`.

## History

- Superseded v1 position: v1 shipped `ZoteroSource`, `ZoteroDownloadProcessor`, `ZoteroItemSource`, `RagZotero`, `WebScraperRequests`/`WebScraperSelenium`, and `GSheetExporter` inside the core Python package while keeping `pyzotero` in `dev` optional dependencies.
- Superseded early v2 draft: proposed `pydantic-ai-slim[mcp]` as the MCP client dependency.
- Superseded v2 position (accepted, then rejected): an optional `[mcp]` extra and an `mcp_servers` map of `MCPServerConfig` entries (`stdio` or Streamable HTTP) in `buttermilk.yaml`, for attaching `zotero-mcp` or corpus MCP servers. `collect()` never used them.
