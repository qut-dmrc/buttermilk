# SPDX-License-Identifier: GPL-3.0-or-later
"""[mcp] extra: buttermilk only validates MCPServerConfig; collect() does not use MCP servers and says so.

These tests check that a validated, env-resolved MCPServerConfig is enough to reach a real local stdio
MCP server with the `mcp` client (the way a study's corpus-preparation script would use it).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from buttermilk import MCPServerConfig
from buttermilk.config import resolve_env_placeholders

pytestmark = [pytest.mark.extras, pytest.mark.anyio]

SERVER = '''
import os
from mcp.server.mcpserver import MCPServer

server = MCPServer("bm-test-corpus")

@server.tool()
def fetch_items(limit: int) -> list[dict]:
    """Return synthetic bibliographic items."""
    assert os.environ["BM_MCP_TOKEN"] == "tok-mcp"
    return [{"key": f"item{i}", "title": f"Title {i}"} for i in range(limit)]

server.run(transport="stdio")
'''


async def test_validated_stdio_config_reaches_a_local_mcp_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BM_MCP_TOKEN", "tok-mcp")
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    cfg = MCPServerConfig(transport="stdio", command=sys.executable, args=[str(script)], env={"BM_MCP_TOKEN": "${BM_MCP_TOKEN}"})
    resolved = MCPServerConfig.model_validate(resolve_env_placeholders(cfg.model_dump()))
    assert resolved.command is not None
    params = StdioServerParameters(command=resolved.command, args=resolved.args, env=resolved.env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        assert [t.name for t in tools.tools] == ["fetch_items"]
        result = await session.call_tool("fetch_items", {"limit": 3})
    assert not result.is_error
    assert "Title 2" in str(result.content)
