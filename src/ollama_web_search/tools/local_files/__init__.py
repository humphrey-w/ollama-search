"""Turn-scoped local-file tools and reference handling."""
from ollama_web_search.tools.local_files.references import (
    LOCAL_FILE_CONTEXT_MARKER,
    ReferencedFiles,
    extract_file_references,
    read_referenced_files,
)
from ollama_web_search.tools.local_files.tool import (
    TOOL_NAMES,
    TOOL_SCHEMAS,
    dispatch,
)

__all__ = [
    "LOCAL_FILE_CONTEXT_MARKER",
    "ReferencedFiles",
    "TOOL_NAMES",
    "TOOL_SCHEMAS",
    "dispatch",
    "extract_file_references",
    "read_referenced_files",
]
