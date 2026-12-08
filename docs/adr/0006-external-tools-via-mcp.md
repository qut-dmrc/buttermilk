# Isolate External Corpora and Tools Behind an MCP (2026-07-28) Client Boundary

## Context and Problem Statement

Buttermilk v1 embedded Zotero synchronization and PDF extraction (`pyzotero`, `libs/zotero.py`, `agents/rag/rag_zotero.py`), Selenium web scraping, Google Sheets export, and TMDB helpers directly inside the core package. That created core-versus-`dev` dependency inversions (`pyzotero` declared in `dev`, runtime failures requiring CI workarounds) and forced core updates whenever external APIs changed. How should v2.0 connect to external corpora and tools?

## Considered Options

- Keep Zotero, Selenium, Sheets, and corpus clients built into core `buttermilk`.
- Connect external tools and bibliographic/corpus services strictly through a Model Context Protocol (MCP `2026-07-28` specification) client boundary, delegating integrations such as Zotero to external MCP servers (e.g., `zotero-mcp`).
- Build an internal Python plugin entry-point system for arbitrary third-party SDK adapters.

## Decision Outcome

Chosen option: "Connect external tools and corpora strictly through an MCP (`2026-07-28`) client boundary", because running external integrations out-of-process behind versioned MCP schemas keeps third-party SDKs, OAuth tokens, and filesystem caches out of Buttermilk's dependency tree while staying interoperable across research tools.

### Consequences

- Good, because `pyzotero`, `selenium`, `gspread`, and `themoviedb` leave core `buttermilk` dependencies cleanly, removing CI env hacks such as dummy library IDs.
- Good, because projects can attach `zotero-mcp` or domain corpus MCP servers declaratively without forking Buttermilk.
- Bad, because workflows needing live Zotero or external tool access must provision and configure an MCP server process alongside the run.

## History

- Superseded v1 position: v1 shipped `ZoteroSource`, `ZoteroDownloadProcessor`, `ZoteroItemSource`, `RagZotero`, `WebScraperRequests`/`WebScraperSelenium`, and `GSheetExporter` inside `buttermilk/`, while keeping `pyzotero` in `dev` optional dependencies.
