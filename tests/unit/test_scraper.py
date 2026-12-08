"""Unit tests for the scraper tool."""
from unittest.mock import patch

from ollama_web_search.orchestrator import Orchestrator
from ollama_web_search.tools import create_tool_dispatcher
from ollama_web_search.models.source import Source
from ollama_web_search.models.tool_result import ToolResult
from ollama_web_search.tools.page_fetch.tool import _TextExtractor, fetch_page


def test_fetch_page_extracts_clean_text_and_strips_scripts(
        mock_web_url: str) -> None:
    """Test that fetch_page extracts clean text from an HTML page, removing
    scripts, styles, and navigation elements."""
    result = fetch_page(f"{mock_web_url}/article")

    assert "Release Notes" in result.text
    assert "Linux 6.12 introduces sched_ext support." in result.text
    assert "console.log" not in result.text
    assert "color:red" not in result.text
    assert "Menu" not in result.text
    assert len(result.sources) == 1
    assert result.sources[0].url == f"{mock_web_url}/article"
    assert result.sources[0].title == "Test"
    assert result.sources[0].site_name == "Test Publisher"
    assert result.sources[0].site_name_source == "open_graph"


def test_text_extractor_tracks_application_name_metadata_source() -> None:
    """Distinguish application-name metadata from Open Graph metadata."""
    parser = _TextExtractor()
    parser.feed(
        '<meta name="application-name" content=" Example App ">'
    )

    assert parser.get_site_name_metadata() == (
        "Example App",
        "application_name",
    )


def test_text_extractor_returns_no_site_name_metadata_when_missing() -> None:
    """Missing site-name metadata has no value or provenance."""
    parser = _TextExtractor()
    parser.feed("<html><head><title>Article</title></head></html>")

    assert parser.get_site_name_metadata() is None


def test_fetch_page_truncates_long_content(mock_web_url: str) -> None:
    """Test that fetch_page truncates the extracted text to the specified
    maximum number of characters and appends a truncation notice."""
    result = fetch_page(f"{mock_web_url}/article", max_chars=25)
    assert "[Content truncated at 25 characters]" in result.text


def test_fetch_page_records_final_url_after_redirect(
    mock_web_url: str,
) -> None:
    """Test that source links use the final URL after HTTP redirects."""
    result = fetch_page(f"{mock_web_url}/redirect")

    assert result.sources[0].url == f"{mock_web_url}/article"


def test_fetch_page_rejects_invalid_scheme_and_binary_content(
        mock_web_url: str) -> None:
    """Test that fetch_page rejects URLs with invalid schemes (like file://)"""
    assert "Invalid URL" in fetch_page("file:///etc/passwd").text
    assert "Unsupported content type" in fetch_page(
        f"{mock_web_url}/binary"
    ).text


def test_orchestrator_chains_search_then_fetch_page(
    mock_web_url: str,
    evidence_check_response,
) -> None:
    """Test that the Orchestrator can handle a tool call to web_search
    followed by a tool call to fetch_page, and that the final response is
    returned correctly."""
    dispatcher = create_tool_dispatcher()
    orch = Orchestrator(model="qwen3:8b", dispatcher=dispatcher)

    pass1_search = iter([
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {
                    "name": "web_search",
                    "arguments": {"query": "linux 6.12"}}}],
            },
            "done": True,
        }
    ])
    pass2_fetch = iter([
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {
                    "name": "fetch_page",
                    "arguments": {"url": f"{mock_web_url}/article"}}}],
            },
            "done": True,
        }
    ])
    pass3_final = iter([
        {
            "message": {"role": "assistant", "content": "It adds "},
            "done": False
        },
        {
            "message": {"role": "assistant", "content": "sched_ext."},
            "done": True
        },
    ])

    original_dispatch = dispatcher.dispatch
    search_result = ToolResult(
        text=f"URL: {mock_web_url}/article",
        sources=(Source(
            title="Linux Release Notes",
            url=f"{mock_web_url}/article",
        ),),
    )

    with (
        patch(
            "ollama_web_search.clients.ollama.chat_stream",
            side_effect=[
                evidence_check_response(),
                pass1_search,
                pass2_fetch,
                pass3_final,
            ],
        ),
        patch.object(
            dispatcher,
            "dispatch",
            side_effect=lambda name, args, context: (
                search_result
                if name == "web_search"
                else original_dispatch(name, args, context)
            ),
        ),
    ):
        reply = "".join(orch.run_turn("Summarize Linux 6.12 release notes"))

    assert reply == "It adds sched_ext."
    tool_messages = [
        m["content"] for m in orch.messages if m["role"] == "tool"
    ]
    assert len(tool_messages) == 2
    assert "sched_ext support" in tool_messages[1]
