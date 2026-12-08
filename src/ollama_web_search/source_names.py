"""Normalization and precedence rules for retrieved source names."""
from ollama_web_search.models.source import SiteNameSource, Source

_SITE_NAME_SOURCE_PRIORITY: dict[SiteNameSource, int] = {
    "search_provider": 2,
    "open_graph": 1,
    "application_name": 1,
}


def normalize_site_name(value: object) -> str | None:
    """Return a printable, whitespace-normalized site name, if present."""
    if not isinstance(value, str):
        return None

    normalized = "".join(
        character if character.isprintable() else " "
        for character in value
    )
    normalized = " ".join(normalized.split())
    return normalized or None


def prefer_site_name(
    existing: Source,
    candidate: Source,
) -> tuple[str | None, SiteNameSource | None]:
    """Select the higher-priority valid name, retaining existing on ties."""
    existing_name = normalize_site_name(existing.site_name)
    candidate_name = normalize_site_name(candidate.site_name)
    if candidate_name is None:
        return (
            (existing_name, existing.site_name_source)
            if existing_name
            else (None, None)
        )

    if existing_name is None:
        return candidate_name, candidate.site_name_source

    existing_priority = _SITE_NAME_SOURCE_PRIORITY.get(
        existing.site_name_source, 0
    )
    candidate_priority = _SITE_NAME_SOURCE_PRIORITY.get(
        candidate.site_name_source, 0
    )
    if candidate_priority > existing_priority:
        return candidate_name, candidate.site_name_source
    return existing_name, existing.site_name_source
