"""Pytest fixtures for the integration tests."""
import json
import threading
import urllib.parse
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Iterator

import pytest


class _PromptSessionStub:
    """Queued multiline responses for REPL tests."""

    def __init__(self, inputs: list[str]) -> None:
        self.inputs = iter(inputs)
        self.prompts: list[object] = []

    def prompt(self, message: object) -> str:
        """Return the next queued response for a prompt."""
        self.prompts.append(message)
        return next(self.inputs)


@pytest.fixture
def prompt_session_stub() -> Callable[[list[str]], _PromptSessionStub]:
    """Provide a factory for a queued prompt session test double."""
    return _PromptSessionStub


@pytest.fixture
def evidence_check_response():
    """Create a mock Ollama response for the evidence sufficiency check."""
    def create_response(
        search_required: bool = False,
        query: str = "",
    ) -> Iterator[dict]:
        content = json.dumps({
            "search_required": search_required,
            "query": query,
        })
        return iter([{
            "message": {"role": "assistant", "content": content},
            "done": True,
        }])

    return create_response


class _MockSearXNGHandler(BaseHTTPRequestHandler):
    """Lightweight HTTP handler simulating SearXNG's /search JSON endpoint."""

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        """Responds to GET requests with a mock SearXNG JSON payload."""
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path != "/search" or params.get("format") != ["json"]:
            self.send_response(400)
            self.end_headers()
            return

        query = params.get("q", [""])[0]

        if query == "empty_query":
            payload = {"query": query, "results": []}
        else:
            payload = {
                "query": query,
                "results": [
                    {
                        "title": f"Docs for {query}",
                        "url": "https://example.org",
                        "content": f"Detailed guide about {query}.",
                    },
                    {
                        "title": "Secondary Source",
                        "url": "https://example.org",
                        "content": "Additional context.",
                    },
                ],
            }

        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        # pylint: disable=redefined-builtin
        # Suppress HTTP access logs during pytest execution
        return


class _MockOllamaHandler(BaseHTTPRequestHandler):
    """Lightweight HTTP handler simulating Ollama's /api/chat endpoint."""

    captured_histories: list[list[dict]] = []

    def do_POST(self) -> None:  # pylint: disable=invalid-name
        """Responds to POST /api/chat requests with tool calls or streamed
        tokens."""
        if self.path != "/api/chat":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = payload.get("messages", [])
        _MockOllamaHandler.captured_histories.append(messages)

        if "Decide whether the user's current request needs web search" in (
            messages[0].get("content", "")
        ):
            request = messages[-1].get("content", "")
            current_request = request.rsplit(
                "Current user request:\n",
                maxsplit=1,
            )[-1].strip()
            needs_search = current_request == "What is the latest kernel?"
            chunks = [{
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "search_required": needs_search,
                        "query": "latest Linux kernel version" if needs_search
                        else "",
                    }),
                },
                "done": True,
            }]
            body = "\n".join(json.dumps(c) for c in chunks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        user_turns = [m["content"] for m in messages if m["role"] == "user"]
        has_tool_result = any(m["role"] == "tool" for m in messages)

        # Turn 1, Pass 1: Trigger web_search
        if len(user_turns) == 1 and not has_tool_result:
            chunks = [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "web_search",
                                    "arguments": {"query": user_turns[0]},
                                }
                            }
                        ],
                    },
                    "done": True,
                }
            ]
        # Turn 1, Pass 2: Stream grounded answer
        elif len(user_turns) == 1 and has_tool_result:
            chunks = [
                {
                    "message": {"role": "assistant", "content": "Kernel is "},
                    "done": False,
                },
                {
                    "message": {"role": "assistant", "content": "6.12 [S1]."},
                    "done": True
                },
            ]
        # Turn 2+: Stream direct reply proving multi-turn context retention
        else:
            chunks = [
                {
                    "message": {
                        "role": "assistant",
                        "content": f"You previously asked: {user_turns[0]}",
                    },
                    "done": True,
                }
            ]

        ndjson_body = "\n".join(json.dumps(c) for c in chunks).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(ndjson_body)))
        self.end_headers()
        self.wfile.write(ndjson_body)

    def log_message(self, format: str, *args: object) -> None:
        # pylint: disable=redefined-builtin
        return


class _MockWebPageHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # pylint: disable=invalid-name
        """Serve a simple HTML page or binary content for testing."""
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/article")
            self.end_headers()
        elif self.path == "/article":
            html = (
                "<html><head><title>Test</title>"
                "<meta property='og:site_name' content='Test Publisher'>"
                "<style>body{color:red;}"
                "</style></head><body><nav>Menu</nav><h1>Release Notes</h1>"
                "<p>Linux 6.12 introduces sched_ext support.</p>"
                "<script>console.log('ignore me');</script></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/binary":
            data = b"\x89PNG\r\n\x1a\n"
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        # pylint: disable=redefined-builtin
        return


@pytest.fixture
def mock_web_url() -> Iterator[str]:
    """Start a temporary HTTP server serving mock pages for testing."""
    server = HTTPServer(("127.0.0.1", 0), _MockWebPageHandler)
    _, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def mock_ollama_url() -> Iterator[tuple[str, list[list[dict]]]]:
    """Starts a temporary local HTTP server mimicking Ollama and yields
    (base_url, history_log)."""
    _MockOllamaHandler.captured_histories.clear()
    server = HTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
    _, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        yield f"http://127.0.0.1:{port}", _MockOllamaHandler.captured_histories
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def mock_searxng_url() -> Iterator[str]:
    """Starts a temporary local HTTP server mimicking SearXNG and yields its
    base URL."""
    server = HTTPServer(("127.0.0.1", 0), _MockSearXNGHandler)
    _, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
