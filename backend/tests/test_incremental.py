"""Exercise change detection, reuse, recovery and cleanup with real local Qdrant."""

from contextlib import contextmanager
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from app import indexing, source_files
from app.config import Settings
from app.indexing import RepositoryIndex
from app.manifest import FileEntry, compare_files
from app.vector_store import VectorStore


URL = "https://github.com/owner/repo"
OTHER = "https://github.com/another/repo"


class Embedder:
    model_name = "fixture"
    model_revision = "one"
    dimension = 2
    token_limit = 256
    count_tokens = staticmethod(len)

    def __init__(self):
        self.inputs = []

    def embed_texts(self, texts):
        self.inputs.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, question):
        return [1.0, 0.0]


@pytest.fixture
def project(tmp_path, monkeypatch):
    fixture = SimpleNamespace(
        files={"a.py": "a = 1", "b.py": "b = 2", "ui.ts": "export const value = 3"},
        reads=[], commit="a" * 40,
    )

    @contextmanager
    def snapshot(*args, **kwargs):
        yield SimpleNamespace(commit_sha=fixture.commit)

    def read(repo, args, settings, max_output_bytes):
        blobs = {sha256(text.encode()).hexdigest(): text.encode() for text in fixture.files.values()}
        if args[0] == "ls-tree":
            return b"".join(
                f"100644 blob {sha256(text.encode()).hexdigest()} {len(text.encode())}\t{path}\0".encode()
                for path, text in fixture.files.items()
            )
        fixture.reads.append(blobs[args[-1]])
        return blobs[args[-1]]

    monkeypatch.setattr(indexing, "cached_repository", snapshot)
    monkeypatch.setattr(source_files, "read_git_output", read)
    settings = Settings(
        _env_file=None, index_state_dir=tmp_path / "indexes", chunk_size_chars=128,
        chunk_overlap_chars=0, embedding_batch_size=2,
    )
    store = VectorStore(settings, 2, client=QdrantClient(":memory:"))
    fixture.app = RepositoryIndex(settings, Embedder(), store)
    yield fixture
    store.close()


def test_update_reuses_unchanged_files_and_renames(project):
    app = project.app
    old, _ = app.index(URL)
    project.reads.clear()
    project.files = {"a.py": "a = 1", "c.py": "c = 3", "renamed.ts": project.files["ui.ts"]}
    project.commit = "b" * 40
    result = app.update(URL)
    assert result.generated == 1
    assert project.reads == [b"c = 3"]
    assert result.changes.added == ["c.py"]
    assert result.changes.deleted == ["b.py"]
    assert result.changes.renamed == [("ui.ts", "renamed.ts")]
    assert result.changes.unchanged == ["a.py"]
    active, hits = app.search(URL, "test")
    assert active == result.record and active.index_version != old.index_version
    assert {h.path for h in hits} == set(project.files)
    assert all(f"/blob/{project.commit}/{h.path}#L1-L1" in h.url for h in hits)
    assert app.store.load_backup(old.repo_id) == active
    project.reads.clear()
    assert app.update(URL).same_version
    assert not project.reads


def test_changed_file_reuses_matching_chunks_and_new_duplicates(project):
    app = project.app
    project.files = {"long.py": "x" * 128 + "a" * 90}
    app.index(URL)
    app.embedder.inputs.clear()
    project.files = {"long.py": "x" * 128 + "b" * 90, "copy.py": "b" * 90}
    project.commit = "b" * 40
    result = app.update(URL)
    assert result.record.chunk_count == 3
    assert result.changes.modified == ["long.py"]
    assert app.embedder.inputs == ["b" * 90]
    assert result.generated == 1


def test_new_language_is_rescanned_and_new_secrets_are_excluded(project):
    app = project.app
    app.index(URL)
    project.reads.clear()
    project.files["a.md"] = project.files.pop("a.py")
    project.files["b.py"] = 'password = "dummy-password"'
    project.commit = "b" * 40
    result = app.update(URL)
    assert b"a = 1" in project.reads
    assert result.record.manifest["a.md"].language == "markdown"
    assert "b.py" not in result.record.manifest
    assert result.generated == 0


def test_renames_pair_duplicate_blobs_only_once():
    entry = FileEntry(blob_id="e" * 40, size=1, language="python")
    diff = compare_files({"a": entry}, {"b": entry, "c": entry})
    assert diff.renamed == [("a", "b")] and diff.added == ["c"]


@pytest.mark.parametrize("changed", [False, True])
def test_legacy_record_migrates_without_reembedding_unchanged_text(project, changed):
    app = project.app
    original, _ = app.index(URL)
    app.state.activate(original.model_copy(update={"manifest": None}))
    if changed:
        project.files["a.py"] = "modified"
        project.commit = "c" * 40
    app.embedder.inputs.clear()
    result = app.update(URL)
    assert result.record.manifest
    assert (result.record.index_version == original.index_version) == (not changed)
    assert app.embedder.inputs == (["modified"] if changed else [])


def test_reused_files_count_towards_limits(project):
    app = project.app
    original, _ = app.index(URL)
    project.commit = "d" * 40
    project.files["more.py"] = "more"
    app.settings.max_chunks = 3
    with pytest.raises(ValueError, match="MAX_CHUNKS"):
        app.update(URL)
    assert app.state.load(original.repo_id) == original
    app.settings.max_source_bytes = 12
    with pytest.raises(ValueError, match="MAX_SOURCE_BYTES"):
        source_files.read_source_files(SimpleNamespace(commit_sha=project.commit), app.settings,
                                       previous=original.manifest)


def test_partial_update_failure_preserves_backup_and_old_points(project, monkeypatch):
    app = project.app
    original, _ = app.index(URL)
    project.files["b.py"] = "value = 42"
    project.commit = "b" * 40
    write = app.store.upsert_chunks

    def interrupted(*args):
        write(*args)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(app.store, "upsert_chunks", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        app.update(URL)
    assert app.state.load(original.repo_id) == app.store.load_backup(original.repo_id) == original
    assert app.prune(URL) == {}


def test_repair_validates_all_points_and_needs_no_git_or_embedding(project, monkeypatch):
    app = project.app
    original, _ = app.index(URL)
    path = app.state.directory / f"{original.repo_id}.json"
    path.write_bytes(b"{")
    monkeypatch.setattr(indexing, "cached_repository", lambda *a, **kw: pytest.fail("unexpected Git"))
    app.embedder.inputs.clear()
    assert app.repair(URL) == app.state.load(original.repo_id) == original
    assert not app.embedder.inputs
    path.unlink()
    assert app.repair(URL) == original
    path.unlink()
    app.store.delete_index(original.repo_id, original.index_version)
    with pytest.raises(ValueError, match="incomplete"):
        app.repair(URL)
    assert not path.exists()


def test_stale_backup_guards_repair_and_cleanup(project):
    app = project.app
    old, _ = app.index(URL)
    current, _ = app.index(URL, force=True)
    app.store.backup(old)
    with pytest.raises(ValueError, match="disagree"):
        app.repair(URL)
    with pytest.raises(ValueError, match="matching backup"):
        app.prune(URL, apply=True)
    assert app.state.load(old.repo_id) == current
    assert len(app.store.version_counts(old.repo_id)) == 2


def test_damaged_manifest_can_be_recovered_before_reuse(project):
    app = project.app
    record, _ = app.index(URL)
    path = app.state.directory / f"{record.repo_id}.json"
    payload = json.loads(path.read_bytes())
    payload["manifest"]["a.py"]["blob_id"] = "0" * 40
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="repair"):
        app.update(URL)
    assert app.repair(URL) == record
    assert app.update(URL).same_version


def test_failed_backup_does_not_delete_committed_vectors(project, monkeypatch):
    app = project.app
    with monkeypatch.context() as patch:
        def unavailable(record):
            raise RuntimeError("unavailable")
        patch.setattr(app.store, "backup", unavailable)
        active, _ = app.index(URL)
    assert app.search(URL, "test")[0] == active
    assert app.store.load_backup(active.repo_id) is None
    assert app.index(URL) == (active, True)
    assert app.store.load_backup(active.repo_id) == active


def test_reject_incompatible_model_before_reuse(project):
    app = project.app
    app.index(URL)
    project.commit = "b" * 40
    app.embedder.model_revision = "two"
    with pytest.raises(ValueError, match="configuration changed"):
        app.update(URL)
    with pytest.raises(ValueError, match="configuration changed"):
        app.repair(URL)


def test_prune_preview_apply_and_isolation(project):
    app = project.app
    other, _ = app.index(OTHER)
    old, _ = app.index(URL)
    current, _ = app.index(URL, force=True)
    expected = {old.index_version: old.chunk_count}
    assert app.prune(URL) == expected
    assert app.prune(URL, apply=True) == expected
    assert app.prune(URL) == {}
    assert app.search(URL, "test")[0] == current
    assert app.search(OTHER, "test")[0] == other


def test_paged_reuse_and_locked_writes(project):
    app = project.app
    project.files = {f"src/{n}.js": f"const n = {n}" for n in range(140)}
    old, _ = app.index(URL)
    project.commit = "f" * 40
    project.files["new.js"] = "const n = 0"
    assert app.update(URL).generated == 0
    assert app.prune(URL) == {old.index_version: 140}
    with app.state.writing(old.repo_id):
        with pytest.raises(ValueError, match="in progress"):
            app.prune(URL, apply=True)
