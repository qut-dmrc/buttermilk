# Isolate External Corpora and Tools Behind an MCP (2026-07-28) Client Boundary

## Context and Problem Statement

Buttermilk v1 embedded Zotero synchronization and PDF extraction (`pyzotero`, `libs/zotero.py`, `agents/rag/rag_zotero.py`), Selenium web scraping, Google Sheets export, and TMDB helpers directly inside the core package. That created core-versus-`dev` dependency inversions (`pyzotero` declared in `dev`, runtime failures requiring CI workarounds) and forced core updates whenever external APIs changed. How should v2.0 connect to external corpora and tools?

## Considered Options

- Keep Zotero, Selenium, Sheets, and corpus clients built into core `buttermilk`.
- Connect external tools and bibliographic/corpus services strictly through PydanticAI's native MCP (`2026-07-28` specification) client capability behind an optional `[mcp]` extra (`pydantic-ai-slim[mcp]`), delegating integrations such as Zotero to external MCP servers (e.g., `zotero-mcp`).
- Maintain a custom wrapper module inside `buttermilk` duplicating MCP session lifecycle logic.

## Decision Outcome

Chosen option: "Connect external tools and corpora through `pydantic-ai-slim[mcp]` under an optional `[mcp]` extra", because running external integrations out-of-process behind versioned MCP schemas keeps third-party SDKs, OAuth tokens, and filesystem caches out of Buttermilk's core dependency tree without writing redundant custom MCP client wrappers.

### Consequences

- Good, because `pyzotero`, `selenium`, `gspread`, and `themoviedb` leave Buttermilk dependencies cleanly, removing CI env hacks such as dummy library IDs.
- Good, because projects attach `zotero-mcp` or domain corpus MCP servers declaratively via `[mcp]` without forking Buttermilk or wrapping PydanticAI's native MCP toolset.
- Bad, because workflows needing live Zotero or external tool access must provision and configure an external MCP server process (`stdio` or Streamable HTTP) alongside the run.

## History

- Superseded v1 position: v1 shipped `ZoteroSource`, `ZoteroDownloadProcessor`, `ZoteroItemSource`, `RagZotero`, `WebScraperRequests`/`WebScraperSelenium`, and `GSheetExporter` inside the core Python package while keeping `pyzotero` in `dev` optional dependencies.
