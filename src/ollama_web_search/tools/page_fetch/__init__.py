"""Web page-fetch tool package."""
from ollama_web_search.tools.page_fetch.tool import (
    TOOL_SCHEMA,
    fetch_page,
)

__all__ = ["TOOL_SCHEMA", "fetch_page"]
