"""Exercise the real Git fetch protocol against an offline fixture."""

import subprocess

import pytest

from app import repository_cache as cache
from app.cloning import CloneError, _git_environment
from app.config import Settings
from app.index_state import repository_id
from app.source_files import read_source_files


URL = "https://github.com/owner/repo"


@pytest.fixture
def origin(tmp_path, monkeypatch):
    remote = tmp_path / "local origin"
    remote.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
            cwd=remote, env=_git_environment(), capture_output=True, timeout=10, check=True,
        ).stdout.decode().strip()

    git("init", "--initial-branch=main", "--template=")
    (remote / "same.py").write_bytes(b"unchanged = 1\n")

    def commit(text):
        (remote / "main.py").write_bytes(text.encode())
        git("add", ".")
        git("commit", "-m", "test")
        return git("rev-parse", "HEAD")

    first = commit("value = 1\n")
    original = cache.git_command

    def local_only(directory):
        prefix = original(directory)
        assert "protocol.allow=never" in prefix and "http.followRedirects=false" in prefix
        return prefix + [
            "-c", "protocol.https.allow=never", "-c", "protocol.file.allow=always",
            "-c", f"url.{remote.as_uri()}.insteadOf={URL}",
        ]

    monkeypatch.setattr(cache, "git_command", local_only)
    settings = Settings(_env_file=None, repository_cache_dir=tmp_path / "cache")
    return settings, first, commit, remote


def test_refresh(origin):
    settings, first, commit, remote = origin
    with cache.cached_repository(URL + ".git/", settings) as repo:
        assert repo.commit_sha == first
        assert repo.git_dir.parent.name == repository_id(URL)
        assert not (repo.git_dir / "main.py").exists()
    assert repo.git_dir.is_dir()
    with cache.cached_repository(URL, settings, refresh=True) as same:
        assert same == repo
    second = commit("value = 2\n")
    with cache.cached_repository(URL, settings) as old:
        assert old.commit_sha == first
    with cache.cached_repository(URL, settings, refresh=True) as new:
        assert new.commit_sha == second
        assert not (new.git_dir / "objects/info/alternates").exists()
    remote.rename(remote.with_name("offline"))
    with cache.cached_repository(URL, settings) as reopened:
        files = read_source_files(reopened, settings).files
        assert {f.path: f.content for f in files} == {
            "main.py": "value = 2\n", "same.py": "unchanged = 1\n",
        }
        assert all(f.commit_sha == second for f in files)


def test_failed_refresh(origin):
    settings, first, _, remote = origin
    with cache.cached_repository(URL, settings):
        pass
    remote.rename(remote.with_name("offline"))
    with pytest.raises(CloneError):
        with cache.cached_repository(URL, settings, refresh=True):
            pytest.fail("A failed refresh must not silently return stale code")
    with cache.cached_repository(URL, settings) as repo:
        assert repo.commit_sha == first
        assert len(read_source_files(repo, settings).files) == 2
    assert not list(settings.repository_cache_dir.glob(".fetch-*"))


def test_failed_first_fetch(origin):
    settings, _, _, remote = origin
    remote.rename(remote.with_name("offline"))
    with pytest.raises(CloneError):
        with cache.cached_repository(URL, settings):
            pytest.fail("Failed fetch must not publish a cache")
    assert not (settings.repository_cache_dir / repository_id(URL)).exists()


def test_interrupted_swap(origin):
    settings, first, _, remote = origin
    with cache.cached_repository(URL, settings) as repo:
        directory = repo.git_dir.parent
    remote.rename(remote.with_name("offline"))
    directory.rename(directory.with_suffix(".previous"))
    with cache.cached_repository(URL, settings) as restored:
        assert restored.commit_sha == first
        assert restored.git_dir.is_dir()


def test_index_repairs_missing_vectors_offline(origin, tmp_path):
    from qdrant_client import QdrantClient

    from app.indexing import RepositoryIndex
    from app.vector_store import VectorStore

    class Embedder:
        model_name = "fixture"
        model_revision = "v1"
        dimension = 2
        token_limit = 256
        count_tokens = staticmethod(len)

        def embed_texts(self, texts):
            return [[1.0, 0.0] for _ in texts]

    settings, first, commit, remote = origin
    settings.index_state_dir = tmp_path / "indexes"
    store = VectorStore(settings, 2, client=QdrantClient(":memory:"))
    app = RepositoryIndex(settings, Embedder(), store)
    try:
        original, _ = app.index(URL)
        assert original.commit_sha == first
        second = commit("value = 2\n")
        assert app.index(URL) == (original, True)
        updated, reused = app.index(URL, force=True)
        assert not reused and updated.commit_sha == second
        remote.rename(remote.with_name("offline"))
        store.delete_index(updated.repo_id, updated.index_version)
        repaired, reused = app.index(URL)
        assert not reused and repaired.commit_sha == second
        assert repaired.index_version != updated.index_version
        assert store.count_index(repaired.repo_id, repaired.index_version) == 2
        with pytest.raises(CloneError):
            app.index(URL, force=True)
        assert app.index(URL) == (repaired, True)
    finally:
        store.close()


def test_identity_and_lock(origin):
    settings, _, _, _ = origin
    with cache.cached_repository(URL, settings) as repo:
        with pytest.raises(CloneError, match="in use"):
            with cache.cached_repository(URL, settings, refresh=True):
                pytest.fail("Concurrent refresh must not replace a pinned snapshot")
    marker = repo.git_dir.parent / "repository.url"
    marker.write_bytes(b"https://github.com/owner/other")
    with pytest.raises(CloneError, match="Unexpected"):
        with cache.cached_repository(URL, settings):
            pytest.fail("Must not read another repository's objects")


def test_real_incremental_update(origin, tmp_path):
    from qdrant_client import QdrantClient

    from app.indexing import RepositoryIndex
    from app.vector_store import VectorStore

    class Embedder:
        model_name = "fixture"
        model_revision = "v1"
        dimension = 2
        token_limit = 256
        count_tokens = staticmethod(len)

        def embed_texts(self, texts):
            return [[1.0, 0.0] for _ in texts]

    settings, _, commit, remote = origin
    settings.index_state_dir = tmp_path / "indexes"
    store = VectorStore(settings, 2, client=QdrantClient(":memory:"))
    app = RepositoryIndex(settings, Embedder(), store)
    try:
        app.index(URL)
        (remote / "same.py").rename(remote / "renamed.py")
        (remote / "button.ts").write_bytes(b"export const button = true\n")
        latest = commit("value = 3\n")
        result = app.update(URL)
        assert result.record.commit_sha == latest
        assert result.generated == 2
        assert result.changes.added == ["button.ts"]
        assert result.changes.renamed == [("same.py", "renamed.py")]
        assert result.changes.modified == ["main.py"]
        assert app.update(URL).same_version
    finally:
        store.close()


def test_reject_non_github_url(tmp_path):
    settings = Settings(_env_file=None, repository_cache_dir=tmp_path / "unused")
    with pytest.raises(ValueError):
        with cache.cached_repository("file:///local/repo", settings):
            pytest.fail("Local protocol must be rejected before Git runs")
    assert not settings.repository_cache_dir.exists()
