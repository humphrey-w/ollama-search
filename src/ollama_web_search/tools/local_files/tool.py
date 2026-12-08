"""Model-facing tools for bounded access to explicitly referenced files."""
from typing import Any

from ollama_web_search.tools.local_files.references import ReferencedFiles
from ollama_web_search.models.tool_result import ToolResult
from ollama_web_search.tools.context import ToolContext
from ollama_web_search.tools.registry import ToolRegistry

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_referenced_file",
            "description": (
                "Inspect the outline of a user-referenced large text file. "
                "Use this for broad questions or to locate sections before "
                "searching or reading ranges. Only F-n file IDs are allowed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string"},
                },
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_referenced_file",
            "description": (
                "Find literal, case-insensitive text in a user-referenced "
                "large file and return line-numbered excerpts. Only F-n file "
                "IDs are allowed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string"},
                    "query": {"type": "string"},
                },
                "required": ["file_id", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_referenced_file_range",
            "description": (
                "Read a bounded line range from a user-referenced large text "
                "file. Lines are 1-based; at most 100 lines are returned. "
                "Only F-n file IDs are allowed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["file_id", "start_line", "end_line"],
            },
        },
    },
]
TOOL_NAMES = frozenset(
    schema["function"]["name"] for schema in TOOL_SCHEMAS
)


def dispatch(
    referenced_files: ReferencedFiles | None,
    tool_name: str,
    arguments: Any,
) -> ToolResult:
    """Dispatch a model-requested operation within the authorized file set."""
    if tool_name not in TOOL_NAMES:
        return ToolResult(f"Error: Unknown local file tool '{tool_name}'.")
    if not isinstance(arguments, dict):
        return ToolResult(
            "Error: Local file tool arguments must be an object."
        )
    if referenced_files is None:
        return ToolResult(
            "Error: no user-referenced local files are available."
        )

    file_id = arguments.get("file_id")
    if tool_name == "inspect_referenced_file":
        return referenced_files.inspect(file_id)
    if tool_name == "search_referenced_file":
        return referenced_files.search(file_id, arguments.get("query"))
    return referenced_files.read_range(
        file_id,
        arguments.get("start_line"),
        arguments.get("end_line"),
    )


def register_tools(registry: ToolRegistry) -> None:
    """Register local tools, available only with large referenced files."""
    def is_available(context: ToolContext) -> bool:
        return (
            context.referenced_files is not None
            and context.referenced_files.has_large_files
        )

    for schema in TOOL_SCHEMAS:
        tool_name = schema["function"]["name"]

        def handler(
            context: ToolContext,
            arguments: dict[str, Any],
            *,
            name: str = tool_name,
        ) -> ToolResult:
            return dispatch(context.referenced_files, name, arguments)

        registry.register(
            schema,
            handler,
            is_available=is_available,
            source_bearing=False,
        )
