# Isolate External Corpora and Tools Behind an Optional MCP (2026-07-28) Client Boundary

## Context and Problem Statement

Buttermilk v1 embedded Zotero synchronization and PDF extraction (`pyzotero`, `libs/zotero.py`, `agents/rag/rag_zotero.py`), Selenium web scraping, Google Sheets export, and TMDB helpers directly inside the core package. That created core-versus-`dev` dependency inversions (`pyzotero` declared in `dev`, runtime failures requiring CI workarounds) and forced core updates whenever external APIs changed. How should v2.0 connect to external corpora and tools?

## Considered Options

- Keep Zotero, Selenium, Sheets, and corpus clients built into core `buttermilk`.
- Bind external tools through `pydantic-ai-slim[mcp]`.
- Connect external tools and bibliographic/corpus services strictly through an optional `[mcp]` extra supporting out-of-process Model Context Protocol (`2026-07-28` specification) servers over `stdio` or Streamable HTTP, delegating integrations such as Zotero to external MCP servers (e.g., `zotero-mcp`).

## Decision Outcome

Chosen option: "Connect external tools and corpora through an optional `[mcp]` extra for out-of-process MCP (`2026-07-28`) servers", because running external integrations out-of-process behind versioned MCP schemas keeps third-party SDKs, OAuth tokens, and filesystem caches out of Buttermilk's core dependency tree without coupling core to `pydantic-ai-slim`.

### Consequences

- Good, because `pyzotero`, `selenium`, `gspread`, and `themoviedb` leave Buttermilk dependencies cleanly, removing CI env hacks such as dummy library IDs.
- Good, because projects attach `zotero-mcp` or domain corpus MCP servers declaratively via `[mcp]` (`stdio` or Streamable HTTP) without forking Buttermilk.
- Bad, because workflows needing live Zotero or external tool access must provision and configure an external MCP server process alongside the run.

## History

- Superseded v1 position: v1 shipped `ZoteroSource`, `ZoteroDownloadProcessor`, `ZoteroItemSource`, `RagZotero`, `WebScraperRequests`/`WebScraperSelenium`, and `GSheetExporter` inside the core Python package while keeping `pyzotero` in `dev` optional dependencies.
- Superseded early v2 draft: proposed `pydantic-ai-slim[mcp]` as the MCP client dependency.
