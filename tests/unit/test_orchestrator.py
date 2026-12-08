"""Unit tests for the Orchestrator class."""
from unittest.mock import ANY, patch

import pytest

from ollama_web_search.orchestrator import (
    Orchestrator,
    _normalize_text_tool_calls,
)
from ollama_web_search.tools import create_tool_dispatcher
from ollama_web_search.models.source import SiteNameSource, Source
from ollama_web_search.models.tool_result import ToolResult


def test_normalize_text_tool_calls() -> None:
    """Convert textual tool-call markup into internal tool calls."""
    text = (
        "Checking now.\n"
        "<tool_call>"
        '{"name":"search_referenced_file",'
        '"arguments":"{\\"file_id\\":\\"F2\\",'
        '\\"query\\":\\"VK_DRIVER_FILES\\"}"}'
        "</tool_call>"
    )

    normalized, calls, errors = _normalize_text_tool_calls(text)

    assert normalized == "Checking now."
    assert not errors
    assert calls == [{
        "function": {
            "name": "search_referenced_file",
            "arguments": {
                "file_id": "F2",
                "query": "VK_DRIVER_FILES",
            },
        }
    }]


def test_normalize_text_tool_calls_reports_malformed_payload() -> None:
    """Replace malformed textual tool-call markup with a visible error."""
    normalized, calls, errors = _normalize_text_tool_calls(
        "Before<tool_call>{not json}</tool_call>"
    )

    assert normalized == "Before\n[Unable to parse textual tool call.]"
    assert not calls
    assert errors == ["{not json}"]


def test_direct_reply_without_tool_call(evidence_check_response):
    """Test that the Orchestrator correctly handles a direct reply from the
    model without invoking any tools."""
    orch = Orchestrator(model="llama3.1:8b")

    stream = iter([
        {"message": {"role": "assistant", "content": "4"}, "done": True},
    ])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        side_effect=[evidence_check_response(), stream],
    ) as mock_chat:
        result = "".join(orch.run_turn("What is 2 + 2?"))

    assert result == "4"
    assert mock_chat.call_count == 2


def test_run_turn_includes_explicit_local_file_in_model_context(
    tmp_path,
) -> None:
    """Include a referenced file's contents without requiring model tool
    use."""
    file_path = tmp_path / "context.txt"
    file_path.write_text("A private local fact.", encoding="utf-8")
    orch = Orchestrator(model="llama3.1:8b", enable_search=False)
    answer = iter([{
        "message": {"role": "assistant", "content": "The file says so."},
        "done": True,
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        return_value=answer,
    ) as mock_chat:
        result = "".join(orch.run_turn(f"Summarize @{file_path}"))

    assert result == "The file says so."
    user_message = next(
        message
        for message in mock_chat.call_args.kwargs["messages"]
        if message["role"] == "user"
    )
    assert str(file_path) in user_message["content"]
    assert "A private local fact." in user_message["content"]


def test_large_referenced_file_is_retrieved_by_model_tool_calls(
    tmp_path,
) -> None:
    """Offer bounded local retrieval without embedding large file contents."""
    file_path = tmp_path / "large.txt"
    file_path.write_text(
        "unrelated line\n" * 1000 + "the important marker\n",
        encoding="utf-8",
    )
    orch = Orchestrator(model="llama3.1:8b", enable_search=False)
    search_call = iter([{
        "message": {
            "role": "assistant",
            "content": "I am checking the file before answering.",
            "tool_calls": [{
                "function": {
                    "name": "search_referenced_file",
                    "arguments": {
                        "file_id": "F1",
                        "query": "important marker",
                    },
                }
            }],
        },
        "done": True,
    }])
    final_answer = iter([{
        "message": {
            "role": "assistant",
            "content": "The file contains the important marker.",
        },
        "done": True,
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        side_effect=[search_call, final_answer],
    ) as mock_chat:
        result = "".join(
            orch.run_turn(f"Summarize @{file_path}")
        )

    assert result == "The file contains the important marker."
    first_request = mock_chat.call_args_list[0].kwargs
    available_tools = {
        tool["function"]["name"] for tool in first_request["tools"]
    }
    assert "search_referenced_file" in available_tools
    assert "web_search" not in available_tools
    first_user_message = next(
        message
        for message in first_request["messages"]
        if message["role"] == "user"
    )
    assert "unrelated line\n" * 1000 not in first_user_message["content"]
    assert "Large text file F1" in first_user_message["content"]

    tool_message = next(
        message
        for message in mock_chat.call_args_list[1].kwargs["messages"]
        if message["role"] == "tool"
    )
    assert tool_message["role"] == "tool"
    assert "important marker" in tool_message["content"]


def test_text_tool_call_is_executed_without_displaying_markup(
    tmp_path,
) -> None:
    """Parse textual tool-call blocks and dispatch their arguments."""
    file_path = tmp_path / "large.txt"
    file_path.write_text("unrelated\n" * 1000 + "VK_DRIVER_FILES\n")
    orch = Orchestrator(model="llama3.1:8b", enable_search=False)
    tool_pass = iter([{
        "message": {
            "role": "assistant",
            "content": (
                "<tool_call>"
                '{"name":"search_referenced_file",'
                '"arguments":{"file_id":"F1","query":"VK_DRIVER_FILES"}}'
                "</tool_call>"
            ),
        },
        "done": True,
    }])
    final_pass = iter([{
        "message": {
            "role": "assistant",
            "content": "The file references VK_DRIVER_FILES.",
        },
        "done": True,
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        side_effect=[tool_pass, final_pass],
    ) as mock_chat:
        result = "".join(orch.run_turn(f"Search @{file_path}"))

    assert result == "The file references VK_DRIVER_FILES."
    tool_message = next(
        message
        for message in orch.messages
        if message["role"] == "tool"
    )
    assert "VK_DRIVER_FILES" in tool_message["content"]
    assert mock_chat.call_count == 2


def test_run_turn_reports_local_file_read_errors(tmp_path) -> None:
    """Notify the CLI when an explicitly referenced file cannot be read."""
    missing_file = tmp_path / "missing.txt"
    results: list[tuple[str, ToolResult]] = []
    orch = Orchestrator(
        model="llama3.1:8b",
        enable_search=False,
        on_tool_result=lambda name, _args, output: results.append(
            (name, output)
        ),
    )
    answer = iter([{
        "message": {"role": "assistant", "content": "I couldn't read it."},
        "done": True,
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        return_value=answer,
    ):
        list(orch.run_turn(f"Summarize @{missing_file}"))

    assert results[0][0] == "read_file"
    assert "File read error:" in results[0][1].text
    assert "file does not exist" in results[0][1].text


def test_local_file_contents_are_excluded_from_evidence_check_history(
    tmp_path,
    evidence_check_response,
) -> None:
    """Keep attached local contents out of automatic web-search decisions."""
    file_path = tmp_path / "private.txt"
    file_path.write_text("confidential-value-123", encoding="utf-8")
    orch = Orchestrator(model="llama3.1:8b")
    answer_streams = [
        iter([{
            "message": {"role": "assistant", "content": "Noted."},
            "done": True,
        }]),
        iter([{
            "message": {"role": "assistant", "content": "Understood."},
            "done": True,
        }]),
    ]

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        side_effect=[
            *answer_streams[:1],
            evidence_check_response(search_required=False),
            *answer_streams[1:],
        ],
    ) as mock_chat:
        list(orch.run_turn(f"Summarize @{file_path}"))
        list(orch.run_turn("Search the web: what was the main point?"))

    first_answer_request = mock_chat.call_args_list[0].kwargs
    next_evidence_request = mock_chat.call_args_list[1].kwargs["messages"][1]
    assert "confidential-value-123" in \
        first_answer_request["messages"][1]["content"]
    assert "confidential-value-123" not in next_evidence_request["content"]
    assert "private.txt" in next_evidence_request["content"]


def test_local_file_prompt_skips_automatic_web_search(
    tmp_path,
) -> None:
    """Keep explicit file questions local and include a bounded inspection."""
    file_path = tmp_path / "patch.txt"
    file_path.write_text("unrelated\n" * 1000)
    orch = Orchestrator(model="llama3.1:8b")
    answer = iter([{
        "message": {"role": "assistant", "content": "Local answer"},
        "done": True,
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        return_value=answer,
    ) as mock_chat:
        result = "".join(orch.run_turn(
            f"Does @{file_path} affect system Mesa?"
        ))

    assert result == "Local answer"
    assert mock_chat.call_count == 1
    user_message = next(
        message
        for message in mock_chat.call_args.kwargs["messages"]
        if message["role"] == "user"
    )
    assert "lines: 1000" in user_message["content"]


def test_local_file_followup_can_reinspect_previously_referenced_file(
    tmp_path,
    evidence_check_response,
) -> None:
    """Keep earlier explicit file access available for accurate follow-ups."""
    file_path = tmp_path / "large.patch"
    file_path.write_text(("patch line " * 10 + "\n") * 250, encoding="utf-8")
    orch = Orchestrator(model="llama3.1:8b")
    initial_answer = iter([{
        "message": {"role": "assistant", "content": "The patch changes Mesa."},
        "done": True,
    }])
    followup_answer = iter([{
        "message": {
            "role": "assistant",
            "content": "The file has 250 lines.",
        },
        "done": True,
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        side_effect=[
            initial_answer,
            evidence_check_response(search_required=False),
            followup_answer,
        ],
    ) as mock_chat:
        first_answer = "".join(
            orch.run_turn(f"What does @{file_path} do?")
        )
        followup = "".join(
            orch.run_turn("How many lines does the file have?")
        )

    assert first_answer == "The patch changes Mesa."
    assert followup == "The file has 250 lines."
    followup_request = mock_chat.call_args_list[2].kwargs
    available_tools = {
        tool["function"]["name"] for tool in followup_request["tools"]
    }
    assert "inspect_referenced_file" in available_tools
    followup_user_message = next(
        message
        for message in followup_request["messages"]
        if message["role"] == "user"
    )
    assert "lines: 250" in followup_user_message["content"]


def test_external_followup_searches_even_when_local_files_are_available(
    tmp_path,
    evidence_check_response,
) -> None:
    """Search for external patch history instead of guessing from a file."""
    file_path = tmp_path / "large.patch"
    file_path.write_text(("patch line " * 10 + "\n") * 250, encoding="utf-8")
    orch = Orchestrator(model="llama3.1:8b")
    initial_answer = iter([{
        "message": {
            "role": "assistant",
            "content": "The patch changes the Mesa driver.",
        },
        "done": True,
    }])
    final_answer = iter([{
        "message": {
            "role": "assistant",
            "content": "Here are verified historical examples.",
        },
        "done": True,
    }])

    with (
        patch(
            "ollama_web_search.clients.ollama.chat_stream",
            side_effect=[
                initial_answer,
                evidence_check_response(
                    search_required=True,
                    query=(
                        "historically popular software patches under 50 lines"
                    ),
                ),
                final_answer,
            ],
        ) as mock_chat,
        patch.object(
            orch.dispatcher,
            "dispatch",
            return_value=ToolResult("Verified external examples"),
        ) as mock_dispatch,
    ):
        first_answer = "".join(
            orch.run_turn(f"What does @{file_path} do?")
        )
        followup = "".join(
            orch.run_turn(
                "What historically popular patches are under 50 lines?"
            )
        )

    assert first_answer == "The patch changes the Mesa driver."
    assert followup == "Here are verified historical examples."
    mock_dispatch.assert_any_call(
        "web_search",
        {"query": "historically popular software patches under 50 lines"},
        ANY,
    )
    assert mock_dispatch.call_count == 2
    evidence_request = mock_chat.call_args_list[1].kwargs
    assert evidence_request["response_format"] == {
        "type": "object",
        "properties": {
            "search_required": {"type": "boolean"},
            "query": {"type": "string"},
        },
        "required": ["search_required", "query"],
    }


def test_explicit_web_request_with_local_file_runs_web_search(
    tmp_path,
    evidence_check_response,
) -> None:
    """Allow web search when the local-file prompt explicitly requests it."""
    file_path = tmp_path / "patch.txt"
    file_path.write_text("patch details", encoding="utf-8")
    orch = Orchestrator(model="llama3.1:8b")
    final_answer = iter([{
        "message": {"role": "assistant", "content": "Combined answer"},
        "done": True,
    }])

    with (
        patch(
            "ollama_web_search.clients.ollama.chat_stream",
            side_effect=[
                evidence_check_response(
                    search_required=True,
                    query="Mesa patch installation",
                ),
                final_answer,
            ],
        ) as mock_chat,
        patch.object(
            orch.dispatcher,
            "dispatch",
            return_value=ToolResult("web evidence"),
        ) as mock_dispatch,
    ):
        result = "".join(orch.run_turn(
            f"Search the web for Mesa and compare it with @{file_path}"
        ))

    assert result == "Combined answer"
    mock_dispatch.assert_called_once_with(
        "web_search",
        {"query": "Mesa patch installation"},
        ANY,
    )
    assert mock_chat.call_count == 2


def test_tool_call_uses_injected_dispatcher(evidence_check_response):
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
            "ollama_web_search.clients.ollama.chat_stream",
            side_effect=[evidence_check_response(), pass1, pass2]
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
        {"query": "latest kernel"},
        ANY,
    )
    assert mock_chat.call_count == 3
    tool_message = next(
        message for message in orch.messages if message["role"] == "tool"
    )
    assert "https://kernel.org [S1]" in tool_message["content"]
    assert "[S1]" in tool_message["content"]


def test_tool_callbacks_receive_status_and_result(evidence_check_response):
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
            "ollama_web_search.clients.ollama.chat_stream",
            side_effect=[evidence_check_response(), pass1, pass2],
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
            "Title: Rich\nURL: https://example.com [S1]\nSnippet: Demo",
            sources=(Source(
                title="Rich",
                url="https://example.com",
                citation_id="S1",
            ),),
        ),
    )]


def test_internal_source_urls_are_not_given_model_citation_markers(
    evidence_check_response,
):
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
            "ollama_web_search.clients.ollama.chat_stream",
            side_effect=[
                evidence_check_response(),
                first_pass,
                final_pass,
            ],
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


def test_source_catalog_persists_across_turns_and_clears_on_reset():
    """Keep earlier source markers renderable during evidence-backed
    followups."""
    orch = Orchestrator(model="llama3.1:8b")
    source = Source(
        title="Example",
        url="https://example.com",
        citation_id="S1",
    )
    orch.source_catalog[source.citation_id] = source
    # pylint: disable=protected-access
    orch._conversation_file_paths = ("/tmp/referenced.txt",)

    assert orch.source_catalog["S1"].url == "https://example.com"
    orch.reset()
    assert not orch.source_catalog
    assert not orch._conversation_file_paths


@pytest.mark.parametrize(
    ("existing_source", "candidate_source", "expected_name",
     "expected_source"),
    [
        ("search_provider", "open_graph", "Provider name", "search_provider"),
        ("open_graph", "search_provider", "Provider name", "search_provider"),
        ("open_graph", None, "Page name", "open_graph"),
    ],
)
def test_source_catalog_prefers_higher_priority_site_name_metadata(
    existing_source: SiteNameSource,
    candidate_source: SiteNameSource | None,
    expected_name: str,
    expected_source: str,
) -> None:
    """Retain the best site-name signal as tools return a URL repeatedly."""
    url = "https://example.com/article"
    source_id = "S1"
    existing_name = (
        "Provider name"
        if existing_source == "search_provider"
        else "Page name"
    )
    candidate_name = (
        "Provider name"
        if candidate_source == "search_provider"
        else "Page name"
        if candidate_source is not None
        else None
    )
    existing = Source(
        title="Search result",
        url=url,
        citation_id=source_id,
        site_name=f" {existing_name} ",
        site_name_source=existing_source,
    )
    candidate = Source(
        title="Fetched page",
        url=url,
        site_name=candidate_name,
        site_name_source=candidate_source,
    )
    orch = Orchestrator(model="llama3.1:8b")
    # pylint: disable=protected-access
    orch._source_ids[url] = source_id
    orch.source_catalog[source_id] = existing

    with patch.object(
        orch.dispatcher,
        "dispatch",
        return_value=ToolResult("Page contents", sources=(candidate,)),
    ):
        orch._dispatch_tool("fetch_page", {"url": url})

    resolved = orch.source_catalog[source_id]
    assert resolved.site_name == expected_name
    assert resolved.site_name_source == expected_source


def test_missing_followup_evidence_triggers_search_before_answer(
    evidence_check_response,
):
    """Search automatically when earlier retrieved evidence is insufficient."""
    dispatcher = create_tool_dispatcher()
    orch = Orchestrator(model="llama3.1:8b", dispatcher=dispatcher)
    orch.messages.append({
        "role": "user",
        "content": "When is the release?",
    })
    orch.messages.append({
        "role": "tool",
        "content": "Title: Release date\nSnippet: December 11, 2026",
    })
    search_result = ToolResult(
        "Title: Campaign details\nURL: https://example.com/acts\n"
        "Snippet: The release has six acts.",
        sources=(Source(
            title="Campaign details",
            url="https://example.com/acts",
        ),),
    )
    gate_stream = evidence_check_response(
        search_required=True,
        query="Path of Exile 2 1.0 campaign number of acts",
    )
    answer_stream = iter([{
        "message": {
            "role": "assistant",
            "content": "The release includes six acts [S1].",
        },
        "done": True,
    }])

    with (
        patch(
            "ollama_web_search.clients.ollama.chat_stream",
            side_effect=[gate_stream, answer_stream],
        ) as mock_chat,
        patch.object(
            dispatcher,
            "dispatch",
            return_value=search_result,
        ) as mock_dispatch,
    ):
        reply = "".join(
            orch.run_turn("How many acts will the release have?")
        )

    assert reply == "The release includes six acts [S1]."
    mock_dispatch.assert_called_once_with(
        "web_search",
        {"query": "Path of Exile 2 1.0 campaign number of acts"},
        ANY,
    )
    assert mock_chat.call_args_list[0].kwargs["response_format"] == {
        "type": "object",
        "properties": {
            "search_required": {"type": "boolean"},
            "query": {"type": "string"},
        },
        "required": ["search_required", "query"],
    }
    search_tool_message = [
        message for message in orch.messages if message["role"] == "tool"
    ][-1]
    assert "[S1]" in search_tool_message["content"]
    assert (
        "https://example.com/acts [S1]"
        in search_tool_message["content"]
    )
