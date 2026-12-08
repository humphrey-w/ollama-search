"""Web source metadata and related type definitions."""
from dataclasses import dataclass
from typing import Literal


SiteNameSource = Literal[
    "search_provider",
    "open_graph",
    "application_name",
]


@dataclass(frozen=True)
class Source:
    """A web source returned by a search or fetch tool."""

    title: str
    url: str
    snippet: str = ""
    citation_id: str | None = None
    site_name: str | None = None
    site_name_source: SiteNameSource | None = None
