"""Verify source filtering and real local Git reading without internet access."""

from pathlib import Path
import subprocess

import pytest

from app import source_files
from app.chunking import chunk_source_files
from app.cloning import ClonedRepository, _git_environment
from app.config import Settings
from app.source_files import path_skip_reason, read_source_files


def install_fake_git(monkeypatch, entries):
    records = []
    blobs = {}
    for number, (path, raw, mode) in enumerate(entries, start=1):
        object_id = f"{number:040x}"
        kind = "commit" if mode == "160000" else "blob"
        size = "-" if kind == "commit" else str(len(raw))
        records.append(
            f"{mode} {kind} {object_id} {size}\t{path}".encode() + b"\0"
        )
        blobs[object_id] = raw

    def fake_read(repository, arguments, settings, max_output_bytes):
        if arguments[0] == "ls-tree":
            return b"".join(records)
        return blobs[arguments[-1]]

    monkeypatch.setattr(source_files, "read_git_output", fake_read)


def scan(monkeypatch, entries, **limits):
    install_fake_git(monkeypatch, entries)
    repository = ClonedRepository(
        "https://github.com/owner/repo", Path("unused.git"), "a" * 40
    )
    return read_source_files(repository, Settings(_env_file=None, **limits))


@pytest.mark.parametrize("path", [
    ".env", ".env.example", "src/secrets.py", "node_modules/a.js",
    "dist/app.js", "app.min.js", "photo.png", "../escape.py",
    "/absolute.py", "src\\bad.py",
])
def test_rejects_excluded_paths(path):
    assert path_skip_reason(path) is not None


def test_keeps_original_text_and_commit(monkeypatch):
    raw = b"  # comment\r\nprint('hello')\r\n"
    result = scan(monkeypatch, [("src/main.py", raw, "100644")])
    assert len(result.files) == 1
    assert result.files[0].content == raw.decode()
    assert result.files[0].path == "src/main.py"
    assert result.files[0].language == "python"
    assert result.files[0].commit_sha == "a" * 40


def test_skips_binary_encoding_secrets_and_nonregular_entries(monkeypatch):
    result = scan(monkeypatch, [
        ("binary.py", b"\0bad", "100644"),
        ("encoded.py", b"\xff", "100644"),
        ("config.py", b'API_KEY = "example-value-12345"', "100644"),
        ("link.py", b"target.py", "120000"),
        ("submodule", b"", "160000"),
    ])
    assert not result.files
    assert result.skipped == {
        "binary_file": 1, "non_utf8_content": 1,
        "suspected_secret": 1, "non_regular_file": 2,
    }


def test_skips_oversized_generated_minified_and_empty(monkeypatch):
    result = scan(monkeypatch, [
        ("big.py", b"x" * 3000, "100644"),
        ("generated.py", b"# @generated\nx = 1\n", "100644"),
        ("dense.js", b"x" * 2001, "100644"),
        ("empty.md", b" \n", "100644"),
    ], max_file_bytes=2500)
    assert not result.files
    assert result.skipped == {
        "oversized_file": 1, "generated_or_minified": 2, "empty_file": 1,
    }


def test_file_count_limit(monkeypatch):
    with pytest.raises(ValueError, match="MAX_FILES"):
        scan(monkeypatch, [
            ("a.py", b"x=1", "100644"),
            ("b.py", b"x=2", "100644"),
        ], max_files=1)


def test_total_source_limit(monkeypatch):
    with pytest.raises(ValueError, match="MAX_SOURCE_BYTES"):
        scan(monkeypatch, [("a.py", b"x=1", "100644")], max_source_bytes=2)


def test_real_local_git_reading_and_chunking(tmp_path):
    """Exercise real Git objects, source reading, and chunking together."""
    git_dir = tmp_path / "repository.git"

    def git(*arguments, data=None):
        result = subprocess.run(
            ["git", "-c", "user.name=RepoMind Test",
             "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", *arguments],
            cwd=tmp_path,
            env=_git_environment(),
            input=data,
            capture_output=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip().decode("ascii")

    git("init", "--bare", "--template=", str(git_dir))
    original = b"# original\r\nprint('hello')\r\n"
    object_id = git("--git-dir", str(git_dir), "hash-object", "-w", "--stdin", data=original)
    tree = git(
        "--git-dir", str(git_dir), "mktree",
        data=(f"100644 blob {object_id}\tmain.py\n"
              f"120000 blob {object_id}\tlink.py\n").encode(),
    )
    commit = git("--git-dir", str(git_dir), "commit-tree", tree, data=b"offline fixture\n")
    repository = ClonedRepository("https://github.com/owner/repo", git_dir, commit)
    settings = Settings(_env_file=None)

    result = read_source_files(repository, settings)
    assert len(result.files) == 1
    assert result.files[0].content == original.decode()
    assert result.skipped == {"non_regular_file": 1}

    chunks = chunk_source_files(result.files, settings)
    assert len(chunks) == 1
    assert chunks[0].content == original.decode()
    assert chunks[0].commit_sha == commit
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 2)
