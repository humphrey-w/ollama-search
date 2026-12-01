"""Unit tests for the Orchestrator class."""
from unittest.mock import patch

from ollama_web_search.orchestrator import Orchestrator
from ollama_web_search.tools import create_tool_dispatcher
from ollama_web_search.models import Source, ToolResult


def test_direct_reply_without_tool_call():
    """Test that the Orchestrator correctly handles a direct reply from the
    model without invoking any tools."""
    orch = Orchestrator(model="llama3.1:8b")

    stream = iter([
        {"message": {"role": "assistant", "content": "4"}, "done": True},
    ])

    with patch(
        "ollama_web_search.ollama_client.chat_stream",
        return_value=stream,
    ) as mock_chat:
        result = "".join(orch.run_turn("What is 2 + 2?"))

    assert result == "4"
    assert mock_chat.call_count == 1


def test_tool_call_uses_injected_dispatcher():
    """Test that the Orchestrator uses the provided ToolDispatcher for tool
    calls."""
    dispatcher = create_tool_dispatcher()
    orch = Orchestrator(model="llama3.1:8b", dispatcher=dispatcher)

    pass1 = iter([
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "web_search",
                            "arguments": {"query": "latest kernel"},
                        }
                    }
                ],
            },
            "done": True,
        }
    ])
    pass2 = iter([
        {"message": {"role": "assistant", "content": "Linux "}, "done": False},
        {"message": {"role": "assistant", "content": "6.12"}, "done": True},
    ])

    with (
        patch(
            "ollama_web_search.ollama_client.chat_stream",
            side_effect=[pass1, pass2]
        ) as mock_chat,
        patch.object(
            dispatcher,
            "dispatch",
            return_value=ToolResult(
                "Title: Kernel\nURL: https://kernel.org\nSnippet: 6.12",
                sources=(Source(
                    title="Kernel",
                    url="https://kernel.org",
                ),),
            ),
        ) as mock_dispatch,
    ):
        result = "".join(orch.run_turn("What is the latest Linux kernel?"))

    assert result == "Linux 6.12"
    mock_dispatch.assert_called_once_with(
        "web_search",
        {"query": "latest kernel"}
    )
    assert mock_chat.call_count == 2
    tool_message = next(
        message for message in orch.messages if message["role"] == "tool"
    )
    assert "https://kernel.org" not in tool_message["content"]
    assert "[S1]" in tool_message["content"]


def test_tool_callbacks_receive_status_and_result():
    """Test that tool activity callbacks receive status and dispatch output."""
    statuses: list[str] = []
    results: list[tuple[str, dict, ToolResult]] = []
    dispatcher = create_tool_dispatcher()
    orch = Orchestrator(
        model="llama3.1:8b",
        dispatcher=dispatcher,
        on_tool_status=statuses.append,
        on_tool_result=lambda name, args, output: results.append(
            (name, args, output)
        ),
    )

    pass1 = iter([{
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "web_search",
                    "arguments": {"query": "terminal markdown"},
                }
            }],
        },
        "done": True,
    }])
    pass2 = iter([{
        "message": {"role": "assistant", "content": "Done"},
        "done": True,
    }])

    with (
        patch(
            "ollama_web_search.ollama_client.chat_stream",
            side_effect=[pass1, pass2],
        ),
        patch.object(
            dispatcher,
            "dispatch",
            return_value=ToolResult(
                "Title: Rich\nURL: https://example.com\nSnippet: Demo",
                sources=(Source(
                    title="Rich",
                    url="https://example.com",
                ),),
            ),
        ),
    ):
        assert "".join(orch.run_turn("Search this")) == "Done"

    assert statuses == ["[Searching: terminal markdown...]"]
    assert results == [(
        "web_search",
        {"query": "terminal markdown"},
        ToolResult(
            "Title: Rich\nURL: [S1]\nSnippet: Demo",
            sources=(Source(
                title="Rich",
                url="https://example.com",
                citation_id="S1",
            ),),
        ),
    )]


def test_internal_source_urls_are_not_given_model_citation_markers():
    """Test that internal source hosts cannot become clickable citations."""
    dispatcher = create_tool_dispatcher()
    orch = Orchestrator(model="llama3.1:8b", dispatcher=dispatcher)
    callbacks: list[ToolResult] = []
    orch.on_tool_result = lambda _name, _args, result: callbacks.append(result)

    first_pass = iter([{
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "web_search",
                    "arguments": {"query": "internal url"},
                }
            }],
        },
        "done": True,
    }])
    final_pass = iter([{
        "message": {"role": "assistant", "content": "Done"},
        "done": True,
    }])

    with (
        patch(
            "ollama_web_search.ollama_client.chat_stream",
            side_effect=[first_pass, final_pass],
        ),
        patch.object(
            dispatcher,
            "dispatch",
            return_value=ToolResult(
                "Title: Internal\nURL: http://go/v1/page",
                sources=(Source(
                    title="Internal",
                    url="http://go/v1/page",
                ),),
            ),
        ),
    ):
        assert "".join(orch.run_turn("Search this")) == "Done"

    tool_message = next(
        message for message in orch.messages if message["role"] == "tool"
    )
    assert "http://go/v1/page" not in tool_message["content"]
    assert "[S1]" not in tool_message["content"]
    assert callbacks[0].sources == ()
