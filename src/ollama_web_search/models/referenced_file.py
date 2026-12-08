"""Metadata and context excerpts for user-referenced local files."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferencedFile:
    """A local file explicitly made available for the current conversation."""

    file_id: str
    requested_path: str
    path: Path
    size: int
    direct_contents: str | None
    preview: str
