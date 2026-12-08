"""Dispatcher for executing tool calls from the tool registry."""
from typing import Any
from ollama_web_search.models.tool_result import ToolResult
from ollama_web_search.tools.context import ToolContext
from ollama_web_search.tools.registry import ToolRegistry


class ToolDispatcher:
    """Resolves and executes tool calls requested by the LLM against a
    ToolRegistry."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def dispatch(
        self,
        tool_name: str,
        arguments: Any,
        context: ToolContext | None = None,
    ) -> ToolResult:
        """Dispatch a tool call and return structured result metadata."""
        if context is None:
            context = ToolContext()
        tool = self.registry.get(tool_name)
        if tool is None:
            return ToolResult(f"Error: Unknown tool '{tool_name}'.")

        if not isinstance(arguments, dict):
            return ToolResult(
                f"Error: Invalid arguments format for '{tool_name}'; "
                "expected an object."
            )
        if (
            tool.is_available is not None
            and not tool.is_available(context)
        ):
            return ToolResult(
                f"Error: Tool '{tool_name}' is not available in this turn."
            )

        try:
            result = tool.handler(context, arguments)
            if isinstance(result, ToolResult):
                return result
            return ToolResult(result)
        except TypeError as e:
            return ToolResult(f"Error executing '{tool_name}': {e}")
        except Exception as e:  # pylint: disable=broad-exception-caught
            return ToolResult(f"Unexpected error in '{tool_name}': {e}")

    def schemas_for(self, context: ToolContext) -> list[dict[str, Any]]:
        """Return schemas for the tools available in this turn context."""
        return self.registry.schemas_for(context)
