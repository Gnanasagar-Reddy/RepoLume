
"""Check chunk content, source locations, and configuration limits."""

from dataclasses import replace
from hashlib import sha256

import pytest
from pydantic import ValidationError

from app.chunking import chunk_source_file, chunk_source_files
from app.config import Settings
from app.source_files import SourceFile


def settings(**overrides):
    return Settings(_env_file=None, **overrides)


def source(content, language="python"):
    return SourceFile(
        "src/example.py",
        language,
        content,
        "a" * 40,
    )


@pytest.mark.parametrize("language", [
    "python", "javascript", "typescript", "markdown",
])
def test_all_supported_languages_keep_exact_content(language):
    text = "first line\nsecond line\n"
    chunks = chunk_source_file(source(text, language), settings())

    assert len(chunks) == 1
    assert chunks[0].content == text
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 2)


def test_preserves_crlf_unicode_and_indentation():
    text = "  # café\r\n  print('hello')\r\n"
    chunk = chunk_source_file(source(text), settings())[0]

    assert chunk.content == text
    assert chunk.start_char == 0
    assert chunk.end_char == len(text)
    assert (chunk.start_line, chunk.end_line) == (1, 2)


def test_repeated_code_maps_to_source_without_losing_lines():
    text = "print('same')\n" * 100
    config = settings(
        chunk_size_chars=128,
        chunk_overlap_chars=20,
    )
    chunks = chunk_source_file(source(text), config)
    covered = set()

    for chunk in chunks:
        assert chunk.content == text[chunk.start_char:chunk.end_char]
        assert len(chunk.content) <= 128
        assert chunk.start_line == text.count(
            "\n", 0, chunk.start_char
        ) + 1
        assert chunk.end_line == text.count(
            "\n", 0, chunk.end_char - 1
        ) + 1
        covered.update(range(chunk.start_char, chunk.end_char))

    assert len(chunks) > 1
    assert all(
        i in covered
        for i, char in enumerate(text)
        if not char.isspace()
    )
    assert [c.start_char for c in chunks] == sorted(
        c.start_char for c in chunks
    )


def test_large_single_line_is_split():
    text = "x" * 400
    chunks = chunk_source_file(
        source(text),
        settings(chunk_size_chars=128, chunk_overlap_chars=20),
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 128 for chunk in chunks)
    assert all(
        chunk.start_line == chunk.end_line == 1
        for chunk in chunks
    )


def test_hash_is_repeatable_and_metadata_is_preserved():
    original = source("def hello():\n    return 1\n")
    first = chunk_source_file(original, settings())[0]
    second = chunk_source_file(original, settings())[0]

    assert first == second
    assert first.chunk_hash == sha256(
        first.content.encode()
    ).hexdigest()
    assert first.path == original.path
    assert first.commit_sha == original.commit_sha


def test_empty_source_produces_no_chunks():
    assert chunk_source_file(source(" \n\t"), settings()) == []


def test_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValidationError):
        settings(chunk_size_chars=128, chunk_overlap_chars=128)


def test_maximum_chunk_count():
    first = source("x = 1\n")
    second = replace(first, path="src/other.py")

    with pytest.raises(ValueError, match="MAX_CHUNKS"):
        chunk_source_files(
            [first, second],
            settings(max_chunks=1),
        )


def test_rejects_unsupported_language():
    with pytest.raises(ValueError, match="Unsupported"):
        chunk_source_file(source("hello", "unknown"), settings())


def test_token_splitting_preserves_original_ranges_and_line_numbers():
    text = "# café\r\nx = '世界'\r\n" * 30
    config = settings()
    chunks = chunk_source_file(
        source(text), config, count_tokens=lambda value: len(value) + 2,
        token_limit=48,
    )
    covered = set()
    for chunk in chunks:
        assert len(chunk.content) + 2 <= 48
        assert chunk.content == text[chunk.start_char:chunk.end_char]
        assert chunk.start_line == text.count("\n", 0, chunk.start_char) + 1
        assert chunk.end_line == text.count("\n", 0, chunk.end_char - 1) + 1
        covered.update(range(chunk.start_char, chunk.end_char))
    assert all(index in covered for index, char in enumerate(text) if not char.isspace())


def test_token_splitting_rejects_a_limit_too_small_for_one_character():
    with pytest.raises(ValueError, match="cannot fit"):
        chunk_source_file(source("x"), settings(), count_tokens=lambda value: 3, token_limit=2)


def test_token_splitting_requires_counter_and_limit_together():
    with pytest.raises(ValueError, match="both"):
        chunk_source_file(source("x"), settings(), count_tokens=len)
