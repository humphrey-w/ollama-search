"""The module manages and dispatches tool calls."""
from collections.abc import Callable
from typing import Any

from ollama_web_search.tools import page_fetch, web_search
from ollama_web_search.tools.context import ToolContext
from ollama_web_search.tools.dispatcher import ToolDispatcher
from ollama_web_search.tools.registry import ToolRegistry
from ollama_web_search.tools.local_files.tool import register_tools
from ollama_web_search.models.tool_result import ToolResult


def _without_context(
    handler: Callable[..., str | ToolResult],
) -> Callable[[ToolContext, dict[str, Any]], str | ToolResult]:
    """Adapt a context-free tool function to the dispatcher handler shape."""
    def invoke(
        context: ToolContext,
        arguments: dict[str, Any],
    ) -> str | ToolResult:
        if not context.web_search_enabled:
            return ToolResult("Web tools are disabled for this turn.")
        return handler(**arguments)

    return invoke


def create_tool_dispatcher() -> ToolDispatcher:
    """Create a ToolDispatcher with registered tools."""
    registry = ToolRegistry()
    registry.register(
        web_search.TOOL_SCHEMA,
        _without_context(web_search.search),
        is_available=lambda context: context.web_search_enabled,
    )
    registry.register(
        page_fetch.TOOL_SCHEMA,
        _without_context(page_fetch.fetch_page),
        is_available=lambda context: context.web_search_enabled,
    )
    register_tools(registry)
    return ToolDispatcher(registry)


__all__ = [
    "ToolRegistry",
    "ToolDispatcher",
    "ToolContext",
    "create_tool_dispatcher",
]
