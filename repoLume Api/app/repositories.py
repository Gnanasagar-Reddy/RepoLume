"""Validate repository addresses before any network access."""

import re
from urllib.parse import urlsplit


def validate_github_url(url: str) -> str:
    """Return a canonical HTTPS GitHub URL, or raise ValueError.

    This validates the address only. It does not prove that the repository
    exists or is public; the ingestion step must check access separately.
    """
    url = url.strip()
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url):
        raise ValueError("Repository URL must not contain whitespace or control characters.")

    try:
        parsed = urlsplit(url)
    except ValueError:
        raise ValueError("Invalid repository URL.") from None

    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
        raise ValueError("Use an HTTPS github.com URL without credentials or a port.")

    if "?" in url or "#" in url:
        raise ValueError("Repository URL must not contain a query string or fragment.")

    parts = parsed.path.removesuffix("/").split("/")
    if len(parts) != 3 or parts[0] != "":
        raise ValueError("Use a repository root URL: https://github.com/owner/repository.")

    owner, repository = parts[1], parts[2].removesuffix(".git")
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", owner):
        raise ValueError("Invalid GitHub owner name.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", repository) or repository in {".", ".."}:
        raise ValueError("Invalid GitHub repository name.")

    return f"https://github.com/{owner}/{repository}"
