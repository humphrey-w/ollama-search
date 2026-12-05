"""Shared data models used across CLI, orchestration, and tools."""
from dataclasses import dataclass
from pathlib import Path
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


@dataclass(frozen=True)
class ToolResult:
    """Structured tool output with model text and optional source metadata."""
    text: str
    sources: tuple[Source, ...] = ()


@dataclass(frozen=True)
class ReferencedFile:
    """Metadata and context excerpts for a user-referenced local file."""

    file_id: str
    requested_path: str
    path: Path
    size: int
    direct_contents: str | None
    preview: str
