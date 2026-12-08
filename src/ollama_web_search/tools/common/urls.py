"""Shared URL validation helpers for source links."""
import ipaddress
from urllib.parse import urlsplit


def is_linkable_source_url(url: str) -> bool:
    """Return whether a URL is a public-looking HTTP(S) source link."""
    if any(character.isspace() or ord(character) < 32 for character in url):
        return False

    try:
        parsed = urlsplit(url.strip())
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return False

    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not host
        or (port is not None and not 0 <= port <= 65535)
        or parsed.username is not None
        or parsed.password is not None
    ):
        return False

    hostname = host.rstrip(".").lower()
    if (
        hostname in {"localhost", "localhost.localdomain"}
        or hostname.endswith((".localhost", ".local", ".internal", ".test"))
    ):
        return False

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return "." in hostname
    return address.is_global
