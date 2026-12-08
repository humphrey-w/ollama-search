"""Structured output from tool calls."""
from dataclasses import dataclass

from ollama_web_search.models.source import Source


@dataclass(frozen=True)
class ToolResult:
    """Structured tool output with model text and optional source metadata."""

    text: str
    sources: tuple[Source, ...] = ()
