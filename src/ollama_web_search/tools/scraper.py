"""HTML scraper tool for Ollama Search."""
from html.parser import HTMLParser
import re
import urllib.error
import urllib.parse
import urllib.request

from ollama_web_search.config import MAX_PAGE_CHARS, REQUEST_TIMEOUT
from ollama_web_search.models.source import SiteNameSource, Source
from ollama_web_search.models.tool_result import ToolResult
from ollama_web_search.source_names import normalize_site_name

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "fetch_page",
        "description": (
            "Fetch and extract the main text content of a webpage URL when "
            "search snippets do not contain enough detail."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full http:// or https:// URL to fetch",
                }
            },
            "required": ["url"],
        },
    },
}

_IGNORED_TAGS = {"script", "style", "noscript", "svg", "nav", "footer",
                 "header"}
_MAX_DOWNLOAD_BYTES = 512 * 1024  # 512 KB safety cap


class _TextExtractor(HTMLParser):
    """Strips HTML tags and skips non-content blocks like scripts and
    styles."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []
        self._title_parts: list[str] = []
        self._in_title = False
        self._site_name = ""
        self._site_name_source: SiteNameSource | None = None

    def handle_starttag(self, tag: str,
                        attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "meta":
            metadata = dict(attrs)
            property_name = (metadata.get("property") or "").lower()
            meta_name = (metadata.get("name") or "").lower()
            source: SiteNameSource | None = None
            if property_name == "og:site_name":
                source = "open_graph"
            elif meta_name == "application-name":
                source = "application_name"
            content = metadata.get("content")
            if source is not None and content:
                self._site_name = content
                self._site_name_source = source
        if tag.lower() == "title":
            self._in_title = True
        if tag.lower() in _IGNORED_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False
        if tag.lower() in _IGNORED_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                if self._in_title:
                    self._title_parts.append(text)
                else:
                    self._chunks.append(text)

    def get_text(self) -> str:
        """Return the extracted text with normalized whitespace."""
        joined = "\n".join(self._chunks)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()

    def get_title(self) -> str:
        """Return the normalized HTML document title."""
        return re.sub(r"\s+", " ", " ".join(self._title_parts)).strip()

    def get_site_name_metadata(
        self,
    ) -> tuple[str, SiteNameSource] | None:
        """Return the normalized site name and its HTML metadata source."""
        site_name = normalize_site_name(self._site_name)
        if site_name is None or self._site_name_source is None:
            return None
        return site_name, self._site_name_source


def fetch_page(
    url: str,
    max_chars: int = MAX_PAGE_CHARS,
) -> ToolResult:
    """Download a webpage and return text plus source metadata."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ToolResult(
            f"Fetch error: Invalid URL '{url}'. Must start with "
            "http:// or https://."
        )

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; OllamaSearchCLI/0.1)",
            "Accept": "text/html,text/plain;q=0.9,*/*;q=0.1",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            final_url = resp.geturl()
            content_type = resp.headers.get("Content-Type", "")
            supported_types = ("text/html", "text/plain", "application/xhtml")
            if not any(t in content_type for t in supported_types):
                return ToolResult(
                    f"Fetch error: Unsupported content type '{content_type}' "
                    f"at {final_url}."
                )

            raw_bytes = resp.read(_MAX_DOWNLOAD_BYTES)
            charset = resp.headers.get_content_charset() or "utf-8"
            html_text = raw_bytes.decode(charset, errors="replace")
    except urllib.error.HTTPError as e:
        return ToolResult(f"Fetch error (HTTP {e.code}) for {url}: {e.reason}")
    except urllib.error.URLError as e:
        return ToolResult(f"Fetch error (unreachable) for {url}: {e.reason}")
    except TimeoutError:
        return ToolResult(f"Fetch error: Timed out fetching {url}.")

    page_title = ""
    site_name_metadata: tuple[str, SiteNameSource] | None = None
    if "text/plain" in content_type:
        cleaned = html_text.strip()
    else:
        parser = _TextExtractor()
        parser.feed(html_text)
        cleaned = parser.get_text()
        page_title = parser.get_title()
        site_name_metadata = parser.get_site_name_metadata()

    if not cleaned:
        return ToolResult(f"No readable text extracted from {url}.")

    if len(cleaned) > max_chars:
        cleaned = (
            f"{cleaned[:max_chars]}\n\n"
            f"[Content truncated at {max_chars} characters]"
        )

    final_url = final_url.strip()
    title = page_title or final_url
    site_name, site_name_source = (
        site_name_metadata
        if site_name_metadata is not None
        else (None, None)
    )
    return ToolResult(
        text=f"URL: {final_url}\n\n{cleaned}",
        sources=(Source(
            title=title,
            url=final_url,
            snippet=cleaned[:300],
            site_name=site_name,
            site_name_source=site_name_source,
        ),),
    )
