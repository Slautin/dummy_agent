from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Mapping

from dummy_agent.tools.base import BaseTool, ToolResult

AsyncMCPCall = Callable[[str, dict[str, Any]], Awaitable[Any]]


class MCPTool(BaseTool):
    """Wrap an MCP tool call behind the local BaseTool interface.

    The wrapper accepts an async callable so this core package does not need to
    own MCP client session setup. Pass a callable such as:

        lambda name, args: session.call_tool(name, args)
    """

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        call_tool: AsyncMCPCall,
        mcp_name: str | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self._call_tool = call_tool
        self._mcp_name = mcp_name or name

    def run(self, **kwargs: Any) -> ToolResult:
        result = _run_async(self._call_tool(self._mcp_name, kwargs))
        return ToolResult(content=str(result), data=result)


def _run_async(awaitable: Awaitable[Any]) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    raise RuntimeError("MCPTool.run cannot be called from an active event loop; use an async agent variant.")
