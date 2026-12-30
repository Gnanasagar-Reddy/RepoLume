"""URL validation must reject unsafe inputs before Git is called."""

import pytest

from app.repositories import validate_github_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/octocat/Hello-World", "https://github.com/octocat/Hello-World"),
        ("https://github.com/octocat/Hello-World.git", "https://github.com/octocat/Hello-World"),
        ("https://github.com/octocat/Hello-World/", "https://github.com/octocat/Hello-World"),
        ("https://github.com/octocat/Hello-World.git/", "https://github.com/octocat/Hello-World"),
        (" https://GITHUB.COM/org-name/repo_name ", "https://github.com/org-name/repo_name"),
    ],
)
def test_normalizes_repository_url(url: str, expected: str) -> None:
    assert validate_github_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://github.com/owner/repo",
        "https://example.com/owner/repo",
        "https://github.com.evil.example/owner/repo",
        "https://github.com@evil.example/owner/repo",
        "https://user:secret@github.com/owner/repo",
        "https://github.com:443/owner/repo",
        "git@github.com:owner/repo.git",
        "file:///tmp/repository",
        "C:/repositories/project",
        "https://github.com/owner",
        "https://github.com//repo",
        "https://github.com/owner/repo/tree/main",
        "https://github.com/owner/repo?ref=main",
        "https://github.com/owner/repo#readme",
        "https://github.com/owner/repo?",
        "https://github.com/owner/repo#",
        "https://github.com/owner/..",
        "https://github.com/owner/.git",
        "https://github.com/owner/%2e%2e",
        "https://github.com/owner/repo//",
        "https://github.com/own\ner/repo",
        "https://github.com/owner/re po",
        "https://github.com/owner/repo\\extra",
        "https://[broken/owner/repo",
    ],
)
def test_rejects_invalid_or_unsafe_url(url: str) -> None:
    with pytest.raises(ValueError):
        validate_github_url(url)
