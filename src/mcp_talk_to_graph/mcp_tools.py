"""MCP client: list and call the query tools of the Fuseki MCP server."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Protocol

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)


class McpUnavailableError(Exception):
    """The MCP server could not be reached."""


class ToolCallError(Exception):
    """The MCP tool reported an error."""


class ToolBackend(Protocol):
    tools: List[Dict[str, Any]]  # [{name, description, inputSchema}]

    async def call(self, name: str, arguments: Dict[str, Any]) -> Any: ...


class _Connection:
    def __init__(self, session: ClientSession, tools: List[Dict[str, Any]]) -> None:
        self._session = session
        self.tools = tools

    async def call(self, name: str, arguments: Dict[str, Any]) -> Any:
        logger.info("MCP tool call: %s args=%s", name, json.dumps(arguments, ensure_ascii=False, default=str))
        started = time.perf_counter()
        result = await self._session.call_tool(name, arguments)
        logger.info("MCP tool %s args=%s returned in %.2fs (isError=%s)", name, json.dumps(arguments, ensure_ascii=False, default=str), time.perf_counter() - started, result.isError)
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.isError:
            logger.warning("MCP tool %s failed (args=%s): %s", name, json.dumps(arguments, ensure_ascii=False, default=str), text)
            raise ToolCallError(text or "tool failed")
        if result.structuredContent is not None:
            return result.structuredContent
        try:
            return json.loads(text)
        except ValueError:
            return text


@asynccontextmanager
async def connect(url: str) -> AsyncIterator[ToolBackend]:
    """One MCP connection per request; yields the tool catalog and a `call` method."""
    logger.info("Connecting to MCP server at %s", url)
    try:
        async with streamablehttp_client(url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                tools = [
                    {"name": t.name, "description": t.description or "", "inputSchema": t.inputSchema}
                    for t in listed.tools
                ]
                logger.info("MCP connected; %d tool(s) available: %s", len(tools), ", ".join(t["name"] for t in tools))
                yield _Connection(session, tools)
    except* (OSError, httpx.HTTPError) as group:
        logger.error("MCP server unreachable at %s: %s", url, group.exceptions[0])
        raise McpUnavailableError(str(group.exceptions[0])) from group
