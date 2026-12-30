"""Exercise staged indexing with real local Qdrant and an offline embedding fixture."""

from contextlib import contextmanager

import pytest
from qdrant_client import QdrantClient

from app import index_state, indexing
from app.answering import answer_question
from app.config import Settings
from app.index_state import IndexState, repository_id
from app.indexing import RepositoryIndex
from app.source_files import SourceFile, SourceScan
from app.vector_store import VectorStore


URL = "https://github.com/owner/repo"


class FakeEmbedder:
    model_name = "offline-test-model"
    model_revision = "fixture-v1"
    dimension = 3
    token_limit = 64

    def __init__(self):
        self.calls = 0
        self.fail_after = None

    def count_tokens(self, text):
        return len(text) + 2

    def embed_texts(self, texts):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("simulated embedding failure")
        assert all(self.count_tokens(text) <= self.token_limit for text in texts)
        self.calls += 1
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, question):
        return [1.0, 0.0, 0.0]


@pytest.fixture
def application(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, index_state_dir=tmp_path / "indexes", embedding_batch_size=1)
    data = {"text": "def hello():\n    return 1\n", "clones": 0}

    @contextmanager
    def fake_clone(url, settings, *, refresh, preferred_commit):
        assert (refresh, preferred_commit) in [(True, None), (False, "a" * 40)]
        data["clones"] += 1
        yield type("Repository", (), {"commit_sha": "a" * 40})()

    def fake_read(repository, settings):
        return SourceScan([SourceFile("src/a file.py", "python", data["text"], "a" * 40)], {})

    monkeypatch.setattr(indexing, "cached_repository", fake_clone)
    monkeypatch.setattr(indexing, "read_source_files", fake_read)
    embedder = FakeEmbedder()
    store = VectorStore(settings, 3, client=QdrantClient(":memory:"))
    instance = RepositoryIndex(settings, embedder, store)
    yield instance, data
    store.close()


def test_completed_index_is_reused_without_clone_or_reembedding(application):
    app, data = application
    first, reused = app.index(URL)
    assert not reused
    calls = app.embedder.calls
    reopened = RepositoryIndex(app.settings, app.embedder, app.store)
    second, reused = reopened.index(URL)
    assert reused
    assert second == first
    assert app.embedder.calls == calls
    assert data["clones"] == 1


def test_search_uses_stored_index_and_builds_commit_pinned_links(application):
    app, data = application
    app.index(URL)
    record, hits = app.search(URL, "How does hello work?")
    assert len(hits) == 1
    assert hits[0].content == data["text"]
    assert f"/blob/{record.commit_sha}/src/a%20file.py#L1-L2" in hits[0].url
    assert data["clones"] == 1


def test_failed_reindex_keeps_old_index_and_removes_partial_vectors(application):
    app, data = application
    original, _ = app.index(URL)
    data["text"] = "x = 1\n" * 100
    app.embedder.calls = 0
    app.embedder.fail_after = 1
    with pytest.raises(RuntimeError, match="simulated"):
        app.index(URL, force=True)
    active = app.state.load(repository_id(URL))
    assert active == original
    assert app.store.count_index(original.repo_id, original.index_version) == original.chunk_count
    assert app.store.client.count(app.store.collection, exact=True).count == original.chunk_count


def test_empty_import_never_activates_an_index(application):
    app, data = application
    data["text"] = ""
    with pytest.raises(ValueError, match="No supported"):
        app.index(URL)
    assert app.state.load(repository_id(URL)) is None


def test_config_change_requires_explicit_reindex(application):
    app, _ = application
    app.index(URL)
    app.embedder.model_revision = "different-model-revision"
    with pytest.raises(ValueError, match="configuration changed"):
        app.index(URL)


def test_search_requires_an_existing_index(application):
    app, data = application
    with pytest.raises(ValueError, match="no active index"):
        app.search(URL, "question")
    assert data["clones"] == 0


@pytest.mark.parametrize("operation", ["ask", "search"])
@pytest.mark.parametrize(("question", "message"), [
    ("  \t", "nonempty"),
    ("x" * 254, "256 tokens.*255"),
    ("x" * 260, "262 tokens.*255"),
])
def test_invalid_question_stops_before_index_access(application, operation, question, message):
    app, _ = application
    app.embedder.token_limit = 256
    # No active record exists. An invalid question should be caught first.
    with pytest.raises(ValueError, match=message):
        if operation == "ask":
            answer_question(app, URL, question)
        else:
            app.search(URL, question)


def test_question_boundary_includes_special_tokens(application):
    app, _ = application
    app.embedder.token_limit = 256
    app.index(URL)
    assert app.search(URL, "x" * 253)[1]


def test_question_respects_smaller_model_and_configured_limits(application):
    app, _ = application
    with pytest.raises(ValueError, match="65 tokens.*64"):
        app.search(URL, "x" * 63)
    app.settings = app.settings.model_copy(update={"max_question_tokens": 12})
    with pytest.raises(ValueError, match="13 tokens.*12"):
        app.search(URL, "x" * 11)


@pytest.mark.parametrize("damaged", [b"{", b"{}", b"\xff"])
def test_only_forced_reindex_recovers_corrupt_state(application, damaged):
    app, data = application
    previous, _ = app.index(URL)
    path = app.state.directory / f"{previous.repo_id}.json"
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match="--reindex"):
        app.index(URL)
    with pytest.raises(ValueError, match="--reindex"):
        app.search(URL, "hello")
    assert data["clones"] == 1
    app.embedder.fail_after = 0
    with pytest.raises(RuntimeError, match="simulated embedding failure"):
        app.index(URL, force=True)
    assert path.read_bytes() == damaged
    app.embedder.fail_after = None
    rebuilt, reused = app.index(URL, force=True)
    assert not reused and rebuilt.index_version != previous.index_version
    assert app.search(URL, "hello")[0] == rebuilt


@pytest.mark.parametrize("changes", [
    {"url": "https://github.com/owner/other"},
    {"url": URL + "/"},
    {"url": "https://example.org/owner/repo"},
    {"repo_id": "0" * 64},
    {"repo_id": repository_id(URL + "2"), "url": URL + "2"},
])
def test_saved_identity_must_match_requested_repository(application, changes):
    app, _ = application
    original, _ = app.index(URL)
    path = app.state.directory / f"{original.repo_id}.json"
    altered = original.model_copy(update=changes)
    path.write_text(altered.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="--reindex"):
        app.search(URL, "hello")
    with pytest.raises(ValueError, match="--reindex"):
        app.index(URL)
    rebuilt, _ = app.index(URL, force=True)
    assert rebuilt.url == URL and rebuilt.repo_id == original.repo_id


def test_activation_refuses_mismatched_url_without_replacing_record(application):
    app, _ = application
    original, _ = app.index(URL)
    with pytest.raises(ValueError, match="repository"):
        app.state.activate(original.model_copy(update={"url": URL + "2"}))
    assert app.state.load(original.repo_id) == original


def test_reuse_accepts_equivalent_github_url(application):
    app, _ = application
    original, _ = app.index(URL)
    assert app.index("https://github.com/Owner/Repo.git/") == (original, True)


def test_missing_vectors_trigger_rebuild(application):
    app, data = application
    original, _ = app.index(URL)
    app.store.delete_index(original.repo_id, original.index_version)
    rebuilt, reused = app.index(URL)
    assert not reused
    assert rebuilt.index_version != original.index_version
    assert data["clones"] == 2


def test_atomic_record_failure_preserves_previous_record(application, monkeypatch):
    app, _ = application
    original, _ = app.index(URL)

    def fail_replace(*args):
        raise OSError("simulated state-write failure")

    monkeypatch.setattr(index_state.os, "replace", fail_replace)
    with pytest.raises(OSError):
        app.index(URL, force=True)
    assert app.state.load(original.repo_id) == original
    assert app.store.client.count(app.store.collection, exact=True).count == original.chunk_count


def test_state_rejects_repository_path_traversal(tmp_path):
    with pytest.raises(ValueError, match="identifier"):
        IndexState(tmp_path).load("../other")


def test_full_offline_index_search_and_answer_flow(application):
    from app.generation import GroundedClaim, GroundedDraft

    app, _ = application
    indexed, _ = app.index(URL)

    class Generator:
        def generate(self, question, record, sources):
            assert record.index_version == indexed.index_version
            assert sources[0].content == "def hello():\n    return 1\n"
            return GroundedDraft(insufficient_evidence=False, claims=[
                GroundedClaim(text="The hello function returns 1.", source_ids=[sources[0].id])
            ])

    result = answer_question(app, URL, "What does hello return?", Generator())
    assert result.answer == "The hello function returns 1. [S1]"
    assert result.citations[0].commit_sha == indexed.commit_sha
    assert result.citations[0].url.endswith("/src/a%20file.py#L1-L2")
