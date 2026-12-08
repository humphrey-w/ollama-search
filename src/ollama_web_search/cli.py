"""The entry point for the Ollama Search CLI."""
import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import os
import re
import sys
from urllib.parse import quote, urlsplit

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.input import vt100_parser
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from prompt_toolkit.keys import Keys
from ollama_web_search.config import DEFAULT_MODEL
from ollama_web_search.clients.ollama import OllamaConnectionError
from ollama_web_search.orchestrator import Orchestrator
from ollama_web_search.models.source import Source
from ollama_web_search.models.tool_result import ToolResult
from ollama_web_search.tools.common.source_names import normalize_site_name
from ollama_web_search.tools.common.urls import is_linkable_source_url

try:
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.text import Text
except ImportError:
    Console = None
    Live = None
    Markdown = None
    Text = None

REPL_HELP = """Available commands:
  /help          Show this help message
  /clear, /reset Clear conversation history
  /history       Show message count in current session
  /search on|off Toggle web search
  /thinking on|off Toggle visibility of model <think> reasoning
  @path          Include a local text file in the prompt context
  @"path with spaces" Quote paths containing spaces
  Enter          Insert a newline in the prompt
  Ctrl+Enter     Submit (on terminals supporting enhanced keys)
  Esc, then Enter Submit (fallback)
  /exit, /quit   Exit interactive chat (or press Ctrl+D)"""

_REPL_INPUT_PROMPT = ANSI("\033[1;34m>>> \033[0m")
_KITTY_CTRL_ENTER_SEQUENCE = "\033[13;5u"
_KITTY_CTRL_C_SEQUENCE = "\033[99;5u"
_KITTY_CTRL_D_SEQUENCE = "\033[100;5u"
_KITTY_KEYBOARD_ENABLE = "\033[>1u"
_KITTY_KEYBOARD_RESTORE = "\033[<u"
_KITTY_KEY_SEQUENCES = {
    _KITTY_CTRL_ENTER_SEQUENCE: (Keys.Escape, Keys.ControlM),
    _KITTY_CTRL_C_SEQUENCE: Keys.ControlC,
    _KITTY_CTRL_D_SEQUENCE: Keys.ControlD,
}
_MAX_CITATION_TITLE_LENGTH = 80
_MULTI_LABEL_TLDS = {
    "co.uk", "com.au", "co.nz", "co.jp", "com.br", "co.in",
    "com.cn", "com.sg", "co.za",
}
_CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
_MARKDOWN_LINK_PATTERN = re.compile(
    r"!?\[([^\[\]]*)\]\(\s*(?:<[^>]*>|[^)]*)\)"
)
_RAW_URL_PATTERN = re.compile(
    r"(?i)\b(?:https?://|www\.)[^\s<>()\]]+"
)
_HTML_ANCHOR_PATTERN = re.compile(
    r"(?is)<a\b[^>]*>(.*?)</a>"
)
_OSC_ESCAPE_PATTERN = re.compile(
    r"\x1b\].*?(?:\x07|\x1b\\)",
    re.DOTALL,
)
_CSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


@contextmanager
def _enhanced_keyboard_mode() -> Iterator[bool]:
    """Temporarily enable Kitty keyboard reporting for interactive
    terminals."""
    if (
        sys.platform == "win32"
        or not sys.stdin.isatty()
        or not sys.stdout.isatty()
    ):
        yield False
        return

    previous_mappings = {
        sequence: ANSI_SEQUENCES.get(sequence)
        for sequence in _KITTY_KEY_SEQUENCES
    }
    ANSI_SEQUENCES.update(_KITTY_KEY_SEQUENCES)
    # Vt100Parser caches recognized sequence prefixes globally.
    getattr(vt100_parser, "_IS_PREFIX_OF_LONGER_MATCH_CACHE").clear()
    try:
        try:
            sys.stdout.write(_KITTY_KEYBOARD_ENABLE)
            sys.stdout.flush()
            yield True
        finally:
            sys.stdout.write(_KITTY_KEYBOARD_RESTORE)
            sys.stdout.flush()
    finally:
        for sequence, previous_mapping in previous_mappings.items():
            if previous_mapping is None:
                ANSI_SEQUENCES.pop(sequence, None)
            else:
                ANSI_SEQUENCES[sequence] = previous_mapping
        getattr(vt100_parser, "_IS_PREFIX_OF_LONGER_MATCH_CACHE").clear()


def _create_repl_session() -> PromptSession[str]:
    """Create the multiline prompt editor with an explicit submit binding."""
    key_bindings = KeyBindings()

    @key_bindings.add("escape", "enter")
    def _accept_multiline(event: KeyPressEvent) -> None:
        event.current_buffer.validate_and_handle()

    return PromptSession(
        multiline=True,
        key_bindings=key_bindings,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="ask",
        description="Query a local Ollama model with web search.",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help=(
            "Optional prompt. Omit to start an interactive multi-turn chat "
            "session."
        ),
    )
    parser.add_argument(
        "-c",
        "--chat",
        action="store_true",
        help=(
            "Stay in interactive multi-turn chat mode after an initial prompt."
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Disable web search and query Ollama directly.",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="Show model reasoning (<think> blocks) instead of hiding them.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Disable Rich terminal formatting.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors while keeping terminal formatting.",
    )
    return parser


def _source_site_label(source: Source) -> str:
    """Return a short publisher label, falling back to the URL hostname."""
    label = normalize_site_name(source.site_name)
    if label:
        if len(label) > _MAX_CITATION_TITLE_LENGTH:
            return label[:_MAX_CITATION_TITLE_LENGTH - 3].rstrip() + "..."
        return label

    host = urlsplit(source.url).hostname
    if not host:
        return "Source"

    host = host.lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    labels = host.split(".")
    suffix = ".".join(labels[-2:])
    if len(labels) >= 3 and suffix in _MULTI_LABEL_TLDS:
        domain_label = labels[-3]
    elif len(labels) >= 2:
        domain_label = labels[-2]
    else:
        domain_label = labels[0]
    if domain_label.isalpha() and len(domain_label) <= 3:
        return domain_label.upper()
    return domain_label.replace("-", " ").title()


def _render_source_citations(
    answer: str,
    sources: dict[str, Source],
    *,
    rich_output: bool,
) -> str:
    """Render only validated source markers as clickable links."""
    citations: dict[str, str] = {}
    previous_marker_end: int | None = None

    def preserve_citation(match: re.Match[str]) -> str:
        nonlocal previous_marker_end
        separator = " " if previous_marker_end == match.start() else ""
        previous_marker_end = match.end()

        source_id = f"S{match.group(1)}"
        source = sources.get(source_id)
        if source is None or not is_linkable_source_url(source.url):
            return ""
        placeholder = f"\x00CITATION{len(citations)}\x00"
        label = _source_site_label(source)
        markdown_label = re.sub(
            r"([\\`*_{}\[\]])",
            r"\\\1",
            label,
        )
        safe_url = quote(
            source.url,
            safe=":/?&=#%+;,@!$'*-._~",
        )
        citations[placeholder] = (
            f"[🌐 {markdown_label}]({safe_url})"
            if rich_output
            else f"[{label}] {source.url}"
        )
        return f"{separator}{placeholder}"

    def remove_untrusted_url(match: re.Match[str]) -> str:
        url = match.group(0)
        return url[len(url.rstrip(".,!?;:")):]

    answer = _OSC_ESCAPE_PATTERN.sub("", answer)
    answer = _CSI_ESCAPE_PATTERN.sub("", answer).replace("\x1b", "")
    answer = _CITATION_PATTERN.sub(preserve_citation, answer)
    answer = _HTML_ANCHOR_PATTERN.sub(r"\1", answer)
    answer = _MARKDOWN_LINK_PATTERN.sub(r"\1", answer)
    answer = _RAW_URL_PATTERN.sub(remove_untrusted_url, answer)
    answer = answer.replace("[", r"\[").replace("]", r"\]")
    for placeholder, link in citations.items():
        answer = answer.replace(placeholder, link)
    return answer


def _execute_turn(
    orchestrator: Orchestrator,
    prompt: str,
    *,
    plain: bool = False,
    no_color: bool = False,
) -> bool:
    """Stream a single turn to stdout. Returns False on fatal connection
    error."""
    use_rich = (
        not plain
        and Console is not None
        and sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
    )
    rich_no_color = no_color or "NO_COLOR" in os.environ
    sources: dict[str, Source] = dict(orchestrator.source_catalog)
    status_live = None

    def collect_sources(output: ToolResult) -> None:
        for source in output.sources:
            if (
                source.citation_id
                and is_linkable_source_url(source.url)
            ):
                sources[source.citation_id] = orchestrator.source_catalog.get(
                    source.citation_id,
                    source,
                )

    if use_rich:
        console = Console(no_color=rich_no_color)
        status_console = Console(stderr=True, no_color=rich_no_color)

        def on_status(status: str) -> None:
            nonlocal status_live
            if status_live is not None:
                status_live.stop()
            status_live = Live(
                Text(status, style="dim"),
                console=status_console,
                transient=True,
                refresh_per_second=12,
            )
            status_live.start()

        def on_result(
            name: str,
            _args: dict,
            output: ToolResult,
        ) -> None:
            nonlocal status_live
            if status_live is not None:
                status_live.stop()
                status_live = None
            collect_sources(output)
            if name == "read_file" and output.text.startswith(
                "File read error:"
            ):
                status_console.print(Text(output.text, style="yellow"))
            elif name in {
                "inspect_referenced_file",
                "search_referenced_file",
                "read_referenced_file_range",
            } and output.text.startswith(("File retrieval error:", "Error:")):
                status_console.print(Text(output.text, style="yellow"))
            elif "error" not in output.text.lower():
                status_console.print(
                    Text(f"✓ {name.replace('_', ' ').title()} complete",
                         style="dim")
                )
    else:
        def on_status(status: str) -> None:
            if no_color or plain:
                print(status, file=sys.stderr)
            else:
                print(f"\033[90m{status}\033[0m", file=sys.stderr)

        def on_result(
            name: str,
            _args: dict,
            output: ToolResult,
        ) -> None:
            collect_sources(output)
            if (
                name == "read_file"
                and output.text.startswith("File read error:")
            ):
                print(output.text, file=sys.stderr)
            elif name in {
                "inspect_referenced_file",
                "search_referenced_file",
                "read_referenced_file_range",
            } and output.text.startswith(("File retrieval error:", "Error:")):
                print(output.text, file=sys.stderr)

    orchestrator.on_tool_status = on_status
    orchestrator.on_tool_result = on_result

    try:
        if use_rich:
            console.print("[bold cyan]Assistant[/bold cyan]")
            answer = ""
            live = Live(
                Text(""),
                console=console,
                transient=True,
                refresh_per_second=12,
            )
            live.start()
            try:
                for chunk in orchestrator.run_turn(prompt):
                    answer += chunk
                    live.update(Text(_render_source_citations(
                        answer,
                        sources,
                        rich_output=False,
                    )), refresh=True)
            finally:
                live.stop()
                if status_live is not None:
                    status_live.stop()
                    status_live = None
            console.print(Markdown(_render_source_citations(
                answer,
                sources,
                rich_output=True,
            )))
        else:
            answer = ""
            for chunk in orchestrator.run_turn(prompt):
                answer += chunk
            print(_render_source_citations(
                answer,
                sources,
                rich_output=False,
            ))
        return True
    except OllamaConnectionError as e:
        print(f"\nError: {e}", file=sys.stderr)
        return False
    except KeyboardInterrupt:
        print("\n\033[90m[Generation interrupted]\033[0m", file=sys.stderr)
        return True


def _handle_slash_command(command: str, orchestrator: Orchestrator) -> bool:
    """Handle REPL slash commands. Returns False if the REPL should exit."""
    parts = command.strip().split()
    cmd = parts[0].lower()

    if cmd in {"/exit", "/quit"}:
        return False
    if cmd in {"/clear", "/reset"}:
        orchestrator.reset()
        print("\033[90m[Conversation history cleared]\033[0m")
    elif cmd == "/history":
        print(
            f"\033[90m[Turns: {orchestrator.turn_count} | "
            f"Messages in context: {len(orchestrator.messages)}]\033[0m"
        )
    elif cmd == "/search":
        if len(parts) == 2 and parts[1].lower() in {"on", "off"}:
            orchestrator.enable_search = parts[1].lower() == "on"
            state = "enabled" if orchestrator.enable_search else "disabled"
            print(f"\033[90m[Web search {state}]\033[0m")
        else:
            print("Usage: /search on|off")
    elif cmd == "/help":
        print(REPL_HELP)
    elif cmd == "/thinking":
        if len(parts) == 2 and parts[1].lower() in {"on", "off"}:
            orchestrator.show_thinking = parts[1].lower() == "on"
            state = "shown" if orchestrator.show_thinking else "hidden"
            print(f"\033[90m[Model thinking {state}]\033[0m")
        else:
            print("Usage: /thinking on|off")
    else:
        print(f"Unknown command '{cmd}'. Type /help for options.")
    return True


def run_repl(
    orchestrator: Orchestrator,
    *,
    plain: bool = False,
    no_color: bool = False,
) -> int:
    """Run an interactive multi-turn terminal chat loop."""
    search_status = "on" if orchestrator.enable_search else "off"
    print(
        f"\033[1mOllama Chat\033[0m (model: {orchestrator.model},"
        f"search: {search_status}) "
        "— Enter for new line, Ctrl+Enter or Esc then Enter to send; "
        "type /help for commands, /exit to quit.\n"
    )
    with _enhanced_keyboard_mode():
        session = _create_repl_session()

        while True:
            try:
                user_input = session.prompt(_REPL_INPUT_PROMPT).strip()
            except EOFError:
                print()
                return 0
            except KeyboardInterrupt:
                print("\n\033[90m(Use /exit or Ctrl+D to quit)\033[0m")
                continue

            if not user_input:
                continue

            if user_input.startswith("/"):
                if not _handle_slash_command(user_input, orchestrator):
                    return 0
                continue

            _execute_turn(
                orchestrator,
                user_input,
                plain=plain,
                no_color=no_color,
            )
            print()


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    orchestrator = Orchestrator(
        model=args.model,
        enable_search=not args.no_search,
        show_thinking=args.show_thinking,
    )

    initial_prompt = " ".join(args.prompt).strip()

    # Single-turn mode when a prompt is given without --chat
    if initial_prompt and not args.chat:
        return (
            0
            if _execute_turn(
                orchestrator,
                initial_prompt,
                plain=args.plain,
                no_color=args.no_color,
            )
            else 2
        )

    # Multi-turn interactive mode
    if initial_prompt:
        if not _execute_turn(
            orchestrator,
            initial_prompt,
            plain=args.plain,
            no_color=args.no_color,
        ):
            return 2
        print()

    return run_repl(
        orchestrator,
        plain=args.plain,
        no_color=args.no_color,
    )


if __name__ == "__main__":
    sys.exit(main())
