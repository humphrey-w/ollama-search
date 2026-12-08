"""Registry for tools that can be used by Ollama's tool-calling API."""
from dataclasses import dataclass
from typing import Any, Callable

from ollama_web_search.models.tool_result import ToolResult
from ollama_web_search.tools.context import ToolContext

ToolHandler = Callable[
    [ToolContext, dict[str, Any]],
    str | ToolResult,
]
ToolAvailability = Callable[[ToolContext], bool]


@dataclass(frozen=True)
class RegisteredTool:
    """Represents a registered tool with its schema and handler."""
    name: str
    schema: dict[str, Any]
    handler: ToolHandler
    is_available: ToolAvailability | None
    source_bearing: bool


class ToolRegistry:
    """Stores tool schemas and maps tool names to their Python handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        schema: dict[str, Any],
        handler: ToolHandler,
        *,
        is_available: ToolAvailability | None = None,
        source_bearing: bool = True,
    ) -> None:
        """Register a context-aware tool handler and its availability rule."""
        name = schema.get("function", {}).get("name")
        if not name:
            raise ValueError("Tool schema must define 'function.name'.")
        self._tools[name] = RegisteredTool(
            name=name,
            schema=schema,
            handler=handler,
            is_available=is_available,
            source_bearing=source_bearing,
        )

    def get(self, name: str) -> RegisteredTool | None:
        """Retrieve a registered tool by name."""
        return self._tools.get(name)

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """Return schemas available with default tool context."""
        return self.schemas_for(ToolContext())

    def schemas_for(self, context: ToolContext) -> list[dict[str, Any]]:
        """Return schemas for tools available in the supplied turn context."""
        return [
            tool.schema
            for tool in self._tools.values()
            if (
                tool.is_available is None
                or tool.is_available(context)
            )
        ]

    def __len__(self) -> int:
        return len(self._tools)
