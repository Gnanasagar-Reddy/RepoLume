"""Exercise the real Qdrant client locally; Docker and model weights are not needed."""

import pytest
from qdrant_client import QdrantClient

from app.chunking import chunk_source_file
from app.config import Settings
from app.source_files import SourceFile
from app.vector_store import VectorStore


def chunk(path="src/example.py"):
    return chunk_source_file(SourceFile(path, "python", "x = 1\n", "a" * 40), Settings(_env_file=None))[0]


@pytest.fixture
def store():
    settings = Settings(_env_file=None)
    instance = VectorStore(settings, 3, client=QdrantClient(":memory:"))
    instance.ensure_collection()
    yield instance
    instance.close()


def test_search_filters_both_repository_and_index_version(store):
    store.upsert_chunks("repo-a", "v1", [chunk("a.py")], [[1.0, 0.0, 0.0]], "test-model")
    store.upsert_chunks("repo-a", "v2", [chunk("new.py")], [[1.0, 0.0, 0.0]], "test-model")
    store.upsert_chunks("repo-b", "v1", [chunk("b.py")], [[1.0, 0.0, 0.0]], "test-model")
    hits = store.search("repo-a", "v1", [1.0, 0.0, 0.0], 8)
    assert len(hits) == 1
    assert hits[0].payload["relative_path"] == "a.py"


def test_upserting_the_same_chunk_does_not_duplicate_it(store):
    for _ in range(2):
        store.upsert_chunks("repo-a", "v1", [chunk()], [[1.0, 0.0, 0.0]], "test-model")
    assert store.count_index("repo-a", "v1") == 1


def test_cleanup_deletes_only_the_failed_version(store):
    for version in ("ready", "failed"):
        store.upsert_chunks("repo-a", version, [chunk()], [[1.0, 0.0, 0.0]], "test-model")
    store.delete_index("repo-a", "failed")
    assert store.count_index("repo-a", "ready") == 1
    assert store.count_index("repo-a", "failed") == 0


def test_rejects_collection_dimension_mismatch(store):
    incompatible = VectorStore(Settings(_env_file=None), 4, client=store.client)
    with pytest.raises(ValueError, match="incompatible"):
        incompatible.ensure_collection()


def test_rejects_wrong_vector_dimension(store):
    with pytest.raises(ValueError, match="dimension"):
        store.upsert_chunks("repo-a", "v1", [chunk()], [[1.0, 0.0]], "test-model")


def test_requires_repository_and_version(store):
    with pytest.raises(ValueError, match="required"):
        store.search("", "v1", [1.0, 0.0, 0.0], 8)


def test_vectors_survive_reopening_local_qdrant(tmp_path):
    settings = Settings(_env_file=None)
    path = str(tmp_path / "qdrant")
    first = VectorStore(settings, 3, client=QdrantClient(path=path))
    try:
        first.ensure_collection()
        first.upsert_chunks("repo-a", "v1", [chunk()], [[1.0, 0.0, 0.0]], "test-model")
    finally:
        first.close()
    reopened = VectorStore(settings, 3, client=QdrantClient(path=path))
    try:
        reopened.ensure_collection()
        assert reopened.count_index("repo-a", "v1") == 1
        assert len(reopened.search("repo-a", "v1", [1.0, 0.0, 0.0], 8)) == 1
    finally:
        reopened.close()
