"""Unit tests for the tool registry and dispatcher."""
import pytest
from ollama_web_search.tools.dispatcher import ToolDispatcher
from ollama_web_search.tools.context import ToolContext
from ollama_web_search.tools.registry import ToolRegistry
from ollama_web_search.models.source import Source
from ollama_web_search.models.tool_result import ToolResult

SAMPLE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "echo_tool",
        "description": "Echoes input text.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
}


def _echo(text: str) -> str:
    return f"echo: {text}"


def _echo_handler(
    _context: ToolContext,
    arguments: dict,
) -> str:
    return _echo(**arguments)


def test_registry_registers_and_exposes_schemas():
    """Test that the ToolRegistry correctly registers tools and exposes their
    schemas."""
    registry = ToolRegistry()
    registry.register(SAMPLE_SCHEMA, _echo_handler)

    assert len(registry) == 1
    assert registry.schemas == [SAMPLE_SCHEMA]
    assert registry.get("echo_tool") is not None


def test_registry_rejects_schema_without_name():
    """Test that the ToolRegistry raises an error when registering a schema"""
    registry = ToolRegistry()
    with pytest.raises(ValueError):
        registry.register(
            {"type": "function"},
            lambda _context, _arguments: "",
        )


def test_dispatcher_executes_registered_tool():
    """Test that the ToolDispatcher correctly executes a registered tool."""
    registry = ToolRegistry()
    registry.register(SAMPLE_SCHEMA, _echo_handler)
    dispatcher = ToolDispatcher(registry)

    assert dispatcher.dispatch(
        "echo_tool",
        {"text": "hello"},
    ).text == "echo: hello"


def test_dispatcher_handles_unknown_tool_and_bad_args():
    """Test that the ToolDispatcher handles unknown tools and invalid
    arguments."""
    registry = ToolRegistry()
    registry.register(SAMPLE_SCHEMA, _echo_handler)
    dispatcher = ToolDispatcher(registry)

    assert "Unknown tool" in dispatcher.dispatch("missing_tool", {}).text
    assert "Error executing" in dispatcher.dispatch(
        "echo_tool",
        {"wrong_param": 123},
    ).text


def test_dispatcher_preserves_structured_results():
    """Test that dispatch returns text and source metadata together."""
    registry = ToolRegistry()
    result = ToolResult(
        "Title: Example\nURL: https://example.com",
        sources=(Source("Example", "https://example.com"),),
    )
    registry.register(SAMPLE_SCHEMA, lambda _context, _arguments: result)
    dispatcher = ToolDispatcher(registry)

    assert dispatcher.dispatch(
        "echo_tool",
        {"text": "hello"},
    ) == result


def test_dispatcher_filters_and_rejects_tools_by_turn_context() -> None:
    """Hide unavailable schemas and reject calls outside their context."""
    registry = ToolRegistry()
    registry.register(
        SAMPLE_SCHEMA,
        _echo_handler,
        is_available=lambda context: context.web_search_enabled,
    )
    dispatcher = ToolDispatcher(registry)

    disabled_context = ToolContext(web_search_enabled=False)
    enabled_context = ToolContext(web_search_enabled=True)

    assert dispatcher.schemas_for(disabled_context) == []
    assert "not available" in dispatcher.dispatch(
        "echo_tool",
        {"text": "hello"},
        disabled_context,
    ).text
    assert dispatcher.schemas_for(enabled_context) == [SAMPLE_SCHEMA]
    assert dispatcher.dispatch(
        "echo_tool",
        {"text": "hello"},
        enabled_context,
    ).text == "echo: hello"
