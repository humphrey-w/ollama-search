"""Tests for bounded retrieval from explicitly referenced local files."""
from ollama_web_search.tools.local_files.references import (
    LOCAL_FILE_CONTEXT_MARKER,
    read_referenced_files,
)
from ollama_web_search.tools.local_files import tool as local_file_tools
from ollama_web_search.tools import create_tool_dispatcher
from ollama_web_search.tools.context import ToolContext


def test_small_file_is_included_directly(tmp_path) -> None:
    """Keep short referenced text immediately available to the model."""
    file_path = tmp_path / "notes with spaces.txt"
    file_path.write_text("A local fact with ``` inside.", encoding="utf-8")

    result = read_referenced_files(
        f'Summarize this: @"{file_path}"'
    )

    assert result is not None
    assert result.paths == (str(file_path),)
    assert result.errors == ()
    assert LOCAL_FILE_CONTEXT_MARKER in result.context
    assert f'"{file_path}"' in result.context
    assert "A local fact with ``` inside." in result.context
    assert "````" in result.context
    assert not result.has_large_files


def test_large_text_file_is_referenced_without_embedding_contents(
    tmp_path,
) -> None:
    """Provide a preview and retrieval tools instead of the full file."""
    file_path = tmp_path / "large.patch"
    content = (
        "diff --git a/example.txt b/example.txt\n"
        "@@ -1 +1 @@\n"
        "-old value\n"
        "+new value\n"
        + ("more patch content\n" * 1000)
    )
    file_path.write_text(content, encoding="utf-8")

    result = read_referenced_files(f"What changes in @{file_path}?")

    assert result is not None
    assert "Large text file F1" in result.context
    assert "diff --git a/example.txt b/example.txt" in result.context
    assert "+new value" in result.context
    assert "more patch content\n" * 1000 not in result.context
    assert len(local_file_tools.TOOL_SCHEMAS) == 3


def test_large_text_file_supports_search_range_and_overview(tmp_path) -> None:
    """Search and read bounded excerpts from any referenced UTF-8 text file."""
    file_path = tmp_path / "large.csv"
    rows = ["name,value", "alpha,1", "target,42", "omega,99"]
    rows.extend(f"row-{index},value-{index}" for index in range(1000))
    file_path.write_text("\n".join(rows), encoding="utf-8")
    result = read_referenced_files(f"Analyze @{file_path}")

    assert result is not None
    assert local_file_tools.dispatch(
        result,
        "search_referenced_file",
        {"file_id": "F1", "query": "target"},
    ).text.startswith("Matches in F1")
    assert "3: target,42" in local_file_tools.dispatch(
        result,
        "search_referenced_file",
        {"file_id": "F1", "query": "target"},
    ).text
    assert "3: target,42" in local_file_tools.dispatch(
        result,
        "read_referenced_file_range",
        {"file_id": "F1", "start_line": 2, "end_line": 4},
    ).text
    overview = local_file_tools.dispatch(
        result,
        "inspect_referenced_file",
        {"file_id": "F1"},
    ).text
    assert "Size:" in overview
    assert "Beginning of file:" in overview


def test_retrieval_cannot_access_unreferenced_paths(tmp_path) -> None:
    """Model-provided file IDs cannot expand beyond the user's references."""
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("a" * 9000, encoding="utf-8")
    second.write_text("private", encoding="utf-8")
    result = read_referenced_files(f"Inspect @{first}")

    assert result is not None
    denied = local_file_tools.dispatch(
        result,
        "read_referenced_file_range",
        {"file_id": str(second), "start_line": 1, "end_line": 1},
    )
    assert "Unknown file ID" in denied.text


def test_local_tools_dispatch_only_with_per_turn_file_context(
    tmp_path,
) -> None:
    """Register local schemas globally but authorize them only per turn."""
    file_path = tmp_path / "large.txt"
    file_path.write_text("line\n" * 2000, encoding="utf-8")
    referenced_files = read_referenced_files(f"Inspect @{file_path}")
    assert referenced_files is not None
    dispatcher = create_tool_dispatcher()
    context = ToolContext(
        web_search_enabled=False,
        referenced_files=referenced_files,
    )

    schema_names = {
        schema["function"]["name"]
        for schema in dispatcher.schemas_for(context)
    }
    assert "inspect_referenced_file" in schema_names
    assert "web_search" not in schema_names
    assert "Size:" in dispatcher.dispatch(
        "inspect_referenced_file",
        {"file_id": "F1"},
        context,
    ).text
    assert "not available" in dispatcher.dispatch(
        "inspect_referenced_file",
        {"file_id": "F1"},
    ).text


def test_retrieval_rejects_invalid_queries_and_line_ranges(tmp_path) -> None:
    """Keep model-requested reads bounded and validate their arguments."""
    file_path = tmp_path / "large.txt"
    file_path.write_text("a\n" * 5000, encoding="utf-8")
    result = read_referenced_files(f"Inspect @{file_path}")

    assert result is not None
    assert "query must be non-empty" in local_file_tools.dispatch(
        result,
        "search_referenced_file",
        {"file_id": "F1", "query": " "},
    ).text
    assert "no longer than 100 lines" in local_file_tools.dispatch(
        result,
        "read_referenced_file_range",
        {"file_id": "F1", "start_line": 1, "end_line": 101},
    ).text


def test_no_explicit_references_does_not_read_files() -> None:
    """Ordinary prompts and email addresses do not trigger file access."""
    assert read_referenced_files(
        "Send a note to person@example.com about a file."
    ) is None


def test_missing_paths_and_directories_are_reported(tmp_path) -> None:
    """Reject missing paths and directories with visible diagnostics."""
    missing_file = tmp_path / "missing.txt"
    directory = tmp_path / "folder"
    directory.mkdir()

    result = read_referenced_files(f"Read @{missing_file} and @{directory}")

    assert result is not None
    assert len(result.errors) == 2
    assert "file does not exist" in result.context
    assert "not a regular file" in result.context


def test_binary_invalid_utf8_and_oversized_files_are_rejected(
    tmp_path,
) -> None:
    """Only bounded regular UTF-8 text files are eligible for retrieval."""
    binary_file = tmp_path / "binary.dat"
    binary_file.write_bytes(b"binary\0data")
    invalid_file = tmp_path / "invalid.txt"
    invalid_file.write_bytes(b"\xff\xfe")
    oversized_file = tmp_path / "oversized.txt"
    oversized_file.write_bytes(b"x" * (32 * 1024 * 1024 + 1))

    result = read_referenced_files(
        f"Inspect @{binary_file} @{invalid_file} @{oversized_file}"
    )

    assert result is not None
    assert len(result.errors) == 3
    assert "binary files are not supported" in result.context
    assert "not valid UTF-8 text" in result.context
    assert "33554432-byte access limit" in result.context


def test_multiple_references_are_deduplicated_and_limited(tmp_path) -> None:
    """Provide stable IDs for distinct references and cap the number."""
    paths = [tmp_path / f"file-{index}.txt" for index in range(6)]
    for path in paths:
        path.write_text("short", encoding="utf-8")
    prompt = "Read " + " ".join(f"@{path}" for path in paths)

    result = read_referenced_files(prompt)

    assert result is not None
    assert len(result.files) == 5
    assert len(result.errors) == 1
    assert "only the first 5 distinct references" in result.errors[0]


def test_retrieval_results_have_a_combined_turn_budget(tmp_path) -> None:
    """Bound how much large-file content can accumulate in conversation."""
    file_path = tmp_path / "large.txt"
    file_path.write_text(
        "\n".join("x" * 2000 for _ in range(100)),
        encoding="utf-8",
    )
    result = read_referenced_files(f"Inspect @{file_path}")

    assert result is not None
    outputs = [
        local_file_tools.dispatch(
            result,
            "read_referenced_file_range",
            {"file_id": "F1", "start_line": 1, "end_line": 100},
        ).text
        for _ in range(6)
    ]
    assert all(len(output) <= 12 * 1024 for output in outputs)
    assert sum(map(len, outputs)) <= 48 * 1024 + 100
    assert "retrieval budget reached" in outputs[-1].lower()
