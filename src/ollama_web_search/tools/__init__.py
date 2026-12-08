"""The module manages and dispatches tool calls."""

from ollama_web_search.tools import page_fetch, web_search
from ollama_web_search.tools.dispatcher import ToolDispatcher
from ollama_web_search.tools.registry import ToolRegistry


def create_tool_dispatcher() -> ToolDispatcher:
    """Create a ToolDispatcher with registered tools."""
    registry = ToolRegistry()
    registry.register(web_search.TOOL_SCHEMA, web_search.search)
    registry.register(page_fetch.TOOL_SCHEMA, page_fetch.fetch_page)
    return ToolDispatcher(registry)


__all__ = [
    "ToolRegistry",
    "ToolDispatcher",
    "create_tool_dispatcher",
]
