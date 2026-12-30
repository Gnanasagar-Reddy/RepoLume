
"""Split source text while retaining verifiable source locations."""

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import re

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from app.config import Settings
from app.source_files import SourceFile


SPLITTER_LANGUAGES = {
    "python": Language.PYTHON,
    "javascript": Language.JS,
    "typescript": Language.TS,
    "markdown": Language.MARKDOWN,
}


@dataclass(frozen=True)
class CodeChunk:
    path: str
    language: str
    commit_sha: str
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    content: str
    chunk_hash: str


def chunk_source_file(
    source: SourceFile,
    settings: Settings,
    *,
    count_tokens: Callable[[str], int] | None = None,
    token_limit: int | None = None,
) -> list[CodeChunk]:
    if (count_tokens is None) != (token_limit is None):
        raise ValueError("Provide both a token counter and a token limit.")
    if token_limit is not None and token_limit < 1:
        raise ValueError("The token limit must be positive.")
    if not source.content.strip():
        return []

    if source.language not in SPLITTER_LANGUAGES:
        raise ValueError(
            f"Unsupported chunking language: {source.language}"
        )

    splitter = RecursiveCharacterTextSplitter.from_language(
        language=SPLITTER_LANGUAGES[source.language],
        chunk_size=settings.chunk_size_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        keep_separator=True,
        strip_whitespace=False,
        add_start_index=True,
    )

    line_starts = [0] + [
        match.end()
        for match in re.finditer(r"\r\n|\r|\n", source.content)
    ]
    chunks = []

    for document in splitter.create_documents([source.content]):
        content = document.page_content
        if not content.strip():
            continue

        start = document.metadata["start_index"]
        end = start + len(content)

        if start < 0 or source.content[start:end] != content:
            raise ValueError(
                "A chunk could not be mapped to its original source."
            )

        if len(content) > settings.chunk_size_chars:
            raise ValueError("A chunk exceeds CHUNK_SIZE_CHARS.")

        ranges = _token_ranges(source.content, start, end, count_tokens, token_limit)
        for piece_start, piece_end in ranges:
            piece = source.content[piece_start:piece_end]
            if not piece.strip():
                continue
            chunks.append(CodeChunk(
                path=source.path,
                language=source.language,
                commit_sha=source.commit_sha,
                start_line=bisect_right(line_starts, piece_start),
                end_line=bisect_right(line_starts, piece_end - 1),
                start_char=piece_start,
                end_char=piece_end,
                content=piece,
                chunk_hash=sha256(piece.encode("utf-8")).hexdigest(),
            ))

    return chunks


def _token_ranges(text, start, end, count_tokens, token_limit):
    """Split oversized pieces using original character offsets, without decoding tokens."""
    if count_tokens is None or count_tokens(text[start:end]) <= token_limit:
        return [(start, end)]
    if end - start <= 1:
        raise ValueError("A source character cannot fit the embedding token limit.")
    middle = (start + end) // 2
    newline = text.rfind("\n", start + (end - start) // 3, middle)
    if newline >= start:
        middle = newline + 1
    if text[middle - 1:middle + 1] == "\r\n" and middle + 1 < end:
        middle += 1
    return (
        _token_ranges(text, start, middle, count_tokens, token_limit)
        + _token_ranges(text, middle, end, count_tokens, token_limit)
    )


def chunk_source_files(
    sources: list[SourceFile],
    settings: Settings,
    *,
    count_tokens: Callable[[str], int] | None = None,
    token_limit: int | None = None,
) -> list[CodeChunk]:
    chunks = []

    for source in sources:
        file_chunks = chunk_source_file(
            source, settings, count_tokens=count_tokens, token_limit=token_limit
        )

        if len(chunks) + len(file_chunks) > settings.max_chunks:
            raise ValueError("Repository exceeds MAX_CHUNKS.")

        chunks.extend(file_chunks)

    return chunks
