"""Per-turn context supplied to tool availability checks and handlers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ollama_web_search.tools.local_files.references import ReferencedFiles


@dataclass(frozen=True)
class ToolContext:
    """Capabilities and settings available for one model turn."""

    web_search_enabled: bool = True
    referenced_files: ReferencedFiles | None = None
