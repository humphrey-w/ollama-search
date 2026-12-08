"""Unit tests for the REPL functionality of the Ollama Web Search CLI."""
import io
from unittest.mock import patch

import pytest
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.input.vt100_parser import Vt100Parser
from prompt_toolkit.keys import Keys

from ollama_web_search import cli
from ollama_web_search.orchestrator import Orchestrator


class _InteractiveTerminal(io.StringIO):
    """String buffer that behaves like an interactive terminal."""

    def isatty(self) -> bool:
        return True


def test_orchestrator_retains_multi_turn_history_and_resets(
    evidence_check_response,
) -> None:
    """Test that the Orchestrator retains multi-turn history and can reset."""
    orch = Orchestrator(model="llama3.1:8b")

    turn1 = iter([{
        "message": {"role": "assistant", "content": "Hi Alice!"},
        "done": True
    }])
    turn2 = iter([{
        "message": {"role": "assistant", "content": "Your name is Alice."},
        "done": True
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        side_effect=[
            evidence_check_response(),
            turn1,
            evidence_check_response(),
            turn2,
        ],
    ):
        r1 = "".join(orch.run_turn("My name is Alice."))
        r2 = "".join(orch.run_turn("What is my name?"))

    assert r1 == "Hi Alice!"
    assert r2 == "Your name is Alice."
    assert orch.turn_count == 2
    assert len(orch.messages) == 5  # 1 system + 2 user + 2 assistant

    orch.reset()
    assert orch.turn_count == 0
    assert len(orch.messages) == 1


def test_orchestrator_rolls_back_on_interruption(
    evidence_check_response,
) -> None:
    """Test that the Orchestrator rolls back the current turn on
    interruption."""
    orch = Orchestrator(model="llama3.1:8b")

    pass1 = iter([
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "test"}
                    }
                }],
            },
            "done": True,
        }
    ])

    def _aborting_stream():
        """Yield a partial response, then simulate user interruption."""
        yield {
            "message": {"role": "assistant", "content": "Partial"},
            "done": False
        }
        raise KeyboardInterrupt()

    with (
        patch("ollama_web_search.clients.ollama.chat_stream",
              side_effect=[
                  evidence_check_response(),
                  pass1,
                  _aborting_stream(),
              ]),
        patch.object(
            orch.dispatcher,
            "dispatch",
            return_value=cli.ToolResult("Some snippet"),
        ),
    ):
        try:
            list(orch.run_turn("Trigger search"))
        except KeyboardInterrupt:
            pass

    # Incomplete turn should be rolled back completely
    assert len(orch.messages) == 1
    assert orch.turn_count == 0


def test_cli_repl_handles_commands_and_exit(
    capsys,
    prompt_session_stub,
) -> None:
    """Test that the CLI REPL handles commands and exits cleanly."""
    user_inputs = iter(["/search off", "/history", "Hello there", "/exit"])

    stream = iter([
        {
            "message": {"role": "assistant", "content": "General "},
            "done": False
        },
        {
            "message": {"role": "assistant", "content": "Kenobi!"},
            "done": True
        },
    ])

    session = prompt_session_stub(list(user_inputs))
    with (
        patch.object(
            cli, "_create_repl_session", return_value=session
        ) as factory,
        patch(
            "ollama_web_search.clients.ollama.chat_stream",
            return_value=stream,
        ),
    ):
        exit_code = cli.main([])

    captured = capsys.readouterr().out
    assert exit_code == 0
    assert "[Web search disabled]" in captured
    assert "[Turns: 0 | Messages in context: 1]" in captured
    assert "General Kenobi!" in captured
    factory.assert_called_once_with()


def test_repl_submits_multiline_prompt_as_one_turn(
    prompt_session_stub,
) -> None:
    """Test that multiline editor input reaches the turn as one prompt."""
    pasted_prompt = "Summarize this:\n- First point\n- Second point"
    session = prompt_session_stub([pasted_prompt, "/exit"])

    orch = Orchestrator(model="llama3.1:8b")
    with (
        patch.object(
            cli, "_create_repl_session", return_value=session
        ) as factory,
        patch.object(cli, "_execute_turn", return_value=True) as execute_turn,
    ):
        assert cli.run_repl(orch) == 0

    factory.assert_called_once_with()
    assert len(session.prompts) == 2
    assert execute_turn.call_args.args[1] == pasted_prompt


def test_repl_multiline_session_submits_with_escape_enter() -> None:
    """Test that the prompt editor has an explicit multiline submit binding."""
    # pylint: disable=protected-access
    session = cli._create_repl_session()
    binding_keys = [
        tuple(str(key) for key in binding.keys)
        for binding in session.app.key_bindings.bindings
    ]

    assert ("Keys.Escape", "Keys.ControlM") in binding_keys


def test_enhanced_keyboard_mode_parses_ctrl_enter_and_preserves_enter(
) -> None:
    """Decode Kitty Ctrl+Enter distinctly while leaving Enter unchanged."""
    terminal = _InteractiveTerminal()
    parsed_keys = []
    # pylint: disable=protected-access
    previous_mapping = ANSI_SEQUENCES.get(cli._KITTY_CTRL_ENTER_SEQUENCE)

    with (
        patch.object(cli.sys, "stdin", terminal),
        patch.object(cli.sys, "stdout", terminal),
        cli._enhanced_keyboard_mode() as enabled,
    ):
        assert enabled
        parser = Vt100Parser(parsed_keys.append)
        parser.feed(cli._KITTY_CTRL_ENTER_SEQUENCE + "\r")
        parser.flush()

    assert [key.key for key in parsed_keys] == [
        Keys.Escape,
        Keys.ControlM,
        Keys.ControlM,
    ]
    assert terminal.getvalue() == (
        cli._KITTY_KEYBOARD_ENABLE + cli._KITTY_KEYBOARD_RESTORE
    )
    assert (
        ANSI_SEQUENCES.get(cli._KITTY_CTRL_ENTER_SEQUENCE) == previous_mapping
    )


def test_enhanced_keyboard_mode_parses_ctrl_c_and_ctrl_d() -> None:
    """Keep interrupt and EOF keys functional in enhanced keyboard mode."""
    terminal = _InteractiveTerminal()
    parsed_keys = []
    # pylint: disable=protected-access
    sequences = (
        cli._KITTY_CTRL_C_SEQUENCE,
        cli._KITTY_CTRL_D_SEQUENCE,
    )
    previous_mappings = {
        sequence: ANSI_SEQUENCES.get(sequence)
        for sequence in sequences
    }

    with (
        patch.object(cli.sys, "stdin", terminal),
        patch.object(cli.sys, "stdout", terminal),
        cli._enhanced_keyboard_mode(),
    ):
        parser = Vt100Parser(parsed_keys.append)
        parser.feed("".join(sequences))
        parser.flush()

    assert [key.key for key in parsed_keys] == [
        Keys.ControlC,
        Keys.ControlD,
    ]
    assert all(
        ANSI_SEQUENCES.get(sequence) == previous_mapping
        for sequence, previous_mapping in previous_mappings.items()
    )


def test_enhanced_keyboard_mode_restores_terminal_after_exception() -> None:
    """Restore the terminal mode and parser mapping if the REPL raises."""
    terminal = _InteractiveTerminal()
    # pylint: disable=protected-access
    previous_mapping = ANSI_SEQUENCES.get(cli._KITTY_CTRL_ENTER_SEQUENCE)

    with (
        patch.object(cli.sys, "stdin", terminal),
        patch.object(cli.sys, "stdout", terminal),
        pytest.raises(RuntimeError, match="prompt failed"),
    ):
        with cli._enhanced_keyboard_mode():
            raise RuntimeError("prompt failed")

    assert terminal.getvalue() == (
        cli._KITTY_KEYBOARD_ENABLE + cli._KITTY_KEYBOARD_RESTORE
    )
    assert (
        ANSI_SEQUENCES.get(cli._KITTY_CTRL_ENTER_SEQUENCE) == previous_mapping
    )


def test_only_registered_source_markers_render_as_links() -> None:
    """Test that generated URLs and unknown source markers cannot link."""
    sources = {
        "S1": cli.Source(
            title="Python",
            url="https://python.org",
            citation_id="S1",
        )
    }

    # pylint: disable=protected-access
    answer = cli._render_source_citations(
        "See [S1]. Fake [site](https://fake.example) and [S99].",
        sources,
        rich_output=True,
    )

    assert answer == (
        "See [🌐 Python](https://python.org). Fake site and ."
    )


def test_plain_output_uses_only_source_catalog_urls() -> None:
    """Test that plain output displays real source URLs inline."""
    sources = {
        "S1": cli.Source(
            title="Python",
            url="https://python.org",
            citation_id="S1",
        )
    }

    # pylint: disable=protected-access
    answer = cli._render_source_citations(
        "See [S1] or https://model-invented.example.",
        sources,
        rich_output=False,
    )

    assert answer == "See [Python] https://python.org or ."


def test_adjacent_citations_are_rendered_separately() -> None:
    """Keep adjacent source links visually distinct in both output modes."""
    sources = {
        "S1": cli.Source(
            title="First",
            url="https://first.example",
            citation_id="S1",
        ),
        "S2": cli.Source(
            title="Second",
            url="https://second.example",
            citation_id="S2",
        ),
        "S3": cli.Source(
            title="Third",
            url="https://third.example",
            citation_id="S3",
        ),
    }
    # pylint: disable=protected-access
    rich_answer = cli._render_source_citations(
        "Claim.[S1][S2][S3]",
        sources,
        rich_output=True,
    )
    plain_answer = cli._render_source_citations(
        "Claim.[S1][S2][S3]",
        sources,
        rich_output=False,
    )

    assert rich_answer == (
        "Claim.[🌐 First](https://first.example) "
        "[🌐 Second](https://second.example) "
        "[🌐 Third](https://third.example)"
    )
    assert plain_answer == (
        "Claim.[First] https://first.example "
        "[Second] https://second.example [Third] https://third.example"
    )


def test_source_citation_labels_use_site_names_and_hostname_fallbacks(
) -> None:
    """Prefer publisher names, with readable hostname and length fallbacks."""
    long_site_name = "A" * 100
    sources = {
        "S1": cli.Source(
            title="Article",
            url="https://docs.example/guide",
            citation_id="S1",
            site_name=" [Guide] *Update* ",
        ),
        "S2": cli.Source(
            title="Article",
            url="https://news.example/article",
            citation_id="S2",
        ),
        "S3": cli.Source(
            title="Article",
            url="https://long.example/article",
            citation_id="S3",
            site_name=long_site_name,
        ),
    }

    # pylint: disable=protected-access
    rich_answer = cli._render_source_citations(
        "[S1] [S2] [S3]",
        sources,
        rich_output=True,
    )
    plain_answer = cli._render_source_citations(
        "[S1] [S2] [S3]",
        sources,
        rich_output=False,
    )

    assert rich_answer.startswith(
        r"[🌐 \[Guide\] \*Update\*](https://docs.example/guide)"
        " [🌐 News](https://news.example/article)"
    )
    assert f"[🌐 {'A' * 77}...](https://long.example/article)" in rich_answer
    assert plain_answer.startswith(
        "[[Guide] *Update*] https://docs.example/guide "
        "[News] https://news.example/article"
    )
    assert f"[{'A' * 77}...] https://long.example/article" in plain_answer


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.ign.com/articles/example", "IGN"),
        ("https://mobalytics.gg/blog/example", "Mobalytics"),
        ("https://www.pathofexile.com/news/example", "Pathofexile"),
        ("https://news.bbc.co.uk/article", "BBC"),
    ],
)
def test_source_site_labels_are_derived_from_domains(
    url: str,
    expected: str,
) -> None:
    """Use concise, recognizable labels when publisher metadata is absent."""
    source = cli.Source(title="Article", url=url)

    # pylint: disable=protected-access
    assert cli._source_site_label(source) == expected


def test_execute_turn_does_not_append_source_list(capsys) -> None:
    """Test that tool sources render inline without a trailing list."""
    orch = Orchestrator(model="llama3.1:8b")

    def fake_run_turn(_prompt: str):
        orch.on_tool_result(
            "web_search",
            {},
            cli.ToolResult(
                "Result",
                sources=(cli.Source(
                    title="Python",
                    url="https://python.org",
                    citation_id="S1",
                ),),
            ),
        )
        yield "Python [S1]."

    with patch.object(orch, "run_turn", side_effect=fake_run_turn):
        # pylint: disable=protected-access
        assert cli._execute_turn(orch, "search", plain=True)

    output = capsys.readouterr().out
    assert "Python [Python] https://python.org." in output
    assert "Sources:" not in output


def test_execute_turn_uses_updated_site_metadata_from_current_tool_results(
    capsys,
) -> None:
    """Render the resolved higher-priority publisher name in this turn."""
    orch = Orchestrator(model="llama3.1:8b")
    page_source = cli.Source(
        title="Article",
        url="https://example.com/article",
        citation_id="S1",
        site_name="Example",
        site_name_source="open_graph",
    )
    orch.source_catalog["S1"] = page_source

    def fake_run_turn(_prompt: str):
        provider_source = cli.Source(
            title="Article",
            url=page_source.url,
            citation_id="S1",
            site_name="Example Publisher",
            site_name_source="search_provider",
        )
        orch.source_catalog["S1"] = provider_source
        assert orch.on_tool_result is not None
        orch.on_tool_result(
            "web_search",
            {},
            cli.ToolResult("Search result", sources=(provider_source,)),
        )
        yield "An answer [S1]."

    with patch.object(orch, "run_turn", side_effect=fake_run_turn):
        # pylint: disable=protected-access
        assert cli._execute_turn(orch, "Search", plain=True)

    assert "An answer [Example Publisher] https://example.com/article." in (
        capsys.readouterr().out
    )


def test_execute_turn_reports_referenced_file_read_errors(
    tmp_path,
    capsys,
) -> None:
    """Make local-file failures visible instead of only telling the model."""
    missing_file = tmp_path / "missing.txt"
    orch = Orchestrator(model="llama3.1:8b", enable_search=False)
    answer = iter([{
        "message": {"role": "assistant", "content": "The file was missing."},
        "done": True,
    }])

    with patch(
        "ollama_web_search.clients.ollama.chat_stream",
        return_value=answer,
    ):
        assert cli._execute_turn(  # pylint: disable=protected-access
            orch,
            f"Summarize @{missing_file}",
            plain=True,
        )

    assert "File read error:" in capsys.readouterr().err
