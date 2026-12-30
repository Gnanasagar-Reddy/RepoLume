
"""Read supported source blobs from the captured Git commit."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath
import re

from app.cloning import ClonedRepository, read_git_output
from app.config import Settings
from app.manifest import FileEntry, Manifest


LANGUAGES = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript",
    ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".mts": "typescript", ".cts": "typescript",
    ".md": "markdown", ".markdown": "markdown",
}

EXCLUDED_DIRS = {
    ".git", "node_modules", "dist", "build", "vendor",
    ".venv", "venv", "env", "__pycache__", "coverage",
    ".next", ".nuxt", ".cache", "generated", "_generated",
}

SECRET_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"""|(?i:\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret(?:[_-]?key)?|password)\b["']?\s*[:=]\s*["'][^"'\r\n]{8,}["'])"""
)


@dataclass(frozen=True)
class SourceFile:
    path: str
    language: str
    content: str
    commit_sha: str


@dataclass
class SourceScan:
    files: list[SourceFile]
    skipped: dict[str, int]
    manifest: Manifest = field(default_factory=dict)
    # Current path -> equivalent source in the previous index.
    reused: dict[str, str] = field(default_factory=dict)


def path_skip_reason(path: str) -> str | None:
    parts = path.split("/")
    if (
        path.startswith("/")
        or "\\" in path
        or any(part in {"", ".", ".."} for part in parts)
        or any(ord(char) < 32 or ord(char) == 127 for char in path)
    ):
        return "unsafe_path"

    lowered = [part.lower() for part in parts]
    name = lowered[-1]

    if any(part in EXCLUDED_DIRS for part in lowered[:-1]):
        return "excluded_directory"

    if name.startswith(".env") or PurePosixPath(name).stem in {
        "secrets", "credentials", "id_rsa", "id_ed25519",
    }:
        return "sensitive_filename"

    if ".min." in name or ".bundle." in name:
        return "generated_or_minified"

    if PurePosixPath(name).suffix not in LANGUAGES:
        return "unsupported_extension"

    return None


def read_source_files(
    repository: ClonedRepository, settings: Settings, *, previous: Manifest | None = None,
) -> SourceScan:
    """List all accepted files, reading only blobs without a compatible prior entry."""
    tree = read_git_output(
        repository,
        ["ls-tree", "-r", "-l", "-z", repository.commit_sha],
        settings,
        max_output_bytes=8 * 1024 * 1024,
    )

    if tree and not tree.endswith(b"\0"):
        raise ValueError("Incomplete Git file listing.")

    records = tree[:-1].split(b"\0") if tree else []
    if len(records) > settings.max_files:
        raise ValueError("Repository exceeds MAX_FILES.")

    files: list[SourceFile] = []
    manifest: Manifest = {}
    reused: dict[str, str] = {}
    previous = previous or {}
    prior_paths = {entry: path for path, entry in previous.items()}
    skipped: Counter[str] = Counter()
    total_read = 0

    for record in records:
        try:
            header, raw_path = record.split(b"\t", 1)
            mode, kind, object_id, size_text = header.decode("ascii").split()
        except (ValueError, UnicodeDecodeError):
            raise ValueError("Invalid Git file metadata.") from None

        if mode not in {"100644", "100755"} or kind != "blob":
            skipped["non_regular_file"] += 1
            continue

        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", object_id):
            raise ValueError("Invalid Git object identifier.")

        try:
            path = raw_path.decode("utf-8")
        except UnicodeDecodeError:
            skipped["non_utf8_path"] += 1
            continue

        reason = path_skip_reason(path)
        if reason:
            skipped[reason] += 1
            continue

        try:
            size = int(size_text)
        except ValueError:
            raise ValueError("Invalid Git file size.") from None

        if size < 0:
            raise ValueError("Invalid Git file size.")

        if size > settings.max_file_bytes:
            skipped["oversized_file"] += 1
            continue

        if total_read + size > settings.max_source_bytes:
            raise ValueError("Repository exceeds MAX_SOURCE_BYTES.")
        total_read += size
        language = LANGUAGES[PurePosixPath(path).suffix.lower()]
        entry = FileEntry(blob_id=object_id, size=size, language=language)
        if entry in prior_paths:
            reused[path] = path if previous.get(path) == entry else prior_paths[entry]
            manifest[path] = entry
            continue

        raw = read_git_output(
            repository,
            ["cat-file", "blob", object_id],
            settings,
            max_output_bytes=settings.max_file_bytes,
        )

        if len(raw) != size:
            raise ValueError("Git blob size does not match its metadata.")

        if b"\0" in raw:
            skipped["binary_file"] += 1
            continue

        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            skipped["non_utf8_content"] += 1
            continue

        if any(ord(char) < 32 and char not in "\t\r\n\f" for char in content):
            skipped["binary_file"] += 1
            continue

        if not content.strip():
            skipped["empty_file"] += 1
            continue

        if SECRET_PATTERN.search(content):
            skipped["suspected_secret"] += 1
            continue

        generated = any(
            marker in content[:2048].lower()
            for marker in (
                "@generated",
                "<auto-generated",
                "automatically generated",
            )
        )

        minified = language != "markdown" and any(
            len(line) > 2000 for line in content.splitlines()
        )

        if generated or minified:
            skipped["generated_or_minified"] += 1
            continue

        manifest[path] = entry
        files.append(
            SourceFile(path, language, content, repository.commit_sha)
        )

    return SourceScan(files=files, skipped=dict(skipped), manifest=manifest, reused=reused)
