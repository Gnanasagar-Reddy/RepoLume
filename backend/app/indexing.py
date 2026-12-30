"""Coordinate cloning, token-safe chunking, embedding, and staged indexing."""

from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from urllib.parse import quote
from uuid import uuid4

from app.chunking import CodeChunk, chunk_source_files
from app.config import Settings
from app.embeddings import EmbeddingService
from app.incremental import PreviousChunks, UpdateResult, checked_chunk
from app.manifest import Manifest, compare_files
from app.index_state import IndexRecord, IndexState, repository_id
from app.repositories import validate_github_url
from app.repository_cache import cached_repository
from app.source_files import read_source_files
from app.vector_store import VectorStore


@dataclass(frozen=True)
class SearchHit:
    path: str
    start_line: int
    end_line: int
    content: str
    score: float
    url: str
    start_char: int
    end_char: int


class RepositoryIndex:
    def __init__(self, settings: Settings, embedder: EmbeddingService, store: VectorStore) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.state = IndexState(settings.index_state_dir)

    def fingerprint(self) -> str:
        configuration = {
            "pipeline": "recursive-token-v1", "model": self.embedder.model_name,
            "model_revision": self.embedder.model_revision,
            "dimension": self.embedder.dimension, "token_limit": self.embedder.token_limit,
            "chunk_size": self.settings.chunk_size_chars,
            "chunk_overlap": self.settings.chunk_overlap_chars,
            "max_files": self.settings.max_files, "max_file_bytes": self.settings.max_file_bytes,
            "max_source_bytes": self.settings.max_source_bytes,
            "collection": self.settings.qdrant_collection,
            "qdrant_url": str(self.settings.qdrant_url),
        }
        return sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()

    def index(self, url: str, force: bool = False) -> tuple[IndexRecord, bool]:
        url = validate_github_url(url)
        repo_id = repository_id(url)
        with self.state.writing(repo_id):
            current = None if force else self.state.load(repo_id)
            self.store.ensure_collection()
            if current is not None:
                self._check_config(current)
                if self.store.count_index(repo_id, current.index_version) == current.chunk_count:
                    self._backup(current)
                    return current, True

            # Missing vectors can be recreated offline from the exact indexed commit.
            with cached_repository(
                url, self.settings, refresh=current is None,
                preferred_commit=current.commit_sha if current else None,
            ) as repository:
                scan = read_source_files(repository, self.settings)
                chunks = self._split(scan.files)
                record, _ = self._publish(
                    url, repository.commit_sha, chunks, scan.manifest or None, len(scan.files),
                )
                return record, False

    def _check_config(self, record: IndexRecord) -> None:
        if (
            record.fingerprint != self.fingerprint()
            or record.dimension != self.embedder.dimension
            or record.embedding_model != self.embedder.model_name
        ):
            raise ValueError("Index configuration changed. Run index with --reindex.")

    def _active(self, repo_id: str) -> IndexRecord:
        record = self.state.load(repo_id)
        if record is None:
            raise ValueError("Repository has no active index. Run repair or index first.")
        self._check_config(record)
        self.store.ensure_collection()
        if self.store.count_index(record.repo_id, record.index_version) != record.chunk_count:
            raise ValueError("Stored vectors are missing. Run index again.")
        return record

    def _split(self, files) -> list[CodeChunk]:
        return chunk_source_files(
            files, self.settings, count_tokens=self.embedder.count_tokens,
            token_limit=self.embedder.token_limit,
        )

    def _backup(self, record: IndexRecord) -> None:
        # Publication already succeeded. Never roll back live vectors on a backup failure.
        try:
            self.store.backup(record)
        except Exception:
            logging.getLogger(__name__).warning(
                "Active index is usable but its metadata backup failed. Run index again to retry."
            )

    def _publish(
        self, url: str, commit: str, chunks: list[CodeChunk], manifest: Manifest | None,
        file_count: int, previous: PreviousChunks | None = None,
    ) -> tuple[IndexRecord, int]:
        if not chunks:
            raise ValueError("No supported source chunks remained after filtering.")
        if len(chunks) > self.settings.max_chunks:
            raise ValueError("Repository exceeds MAX_CHUNKS.")
        repo_id, version = repository_id(url), str(uuid4())
        generated = 0
        try:
            batch_size = self.settings.embedding_batch_size
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                if previous is None:
                    vectors = self.embedder.embed_texts([c.content for c in batch])
                    generated += len(batch)
                else:
                    vectors, new_count = previous.batch(batch, self.embedder)
                    generated += new_count
                self.store.upsert_chunks(repo_id, version, batch, vectors, self.embedder.model_name)
            if self.store.count_index(repo_id, version) != len(chunks):
                raise ValueError("Index verification failed. The previous index remains active.")
            record = IndexRecord(
                repo_id=repo_id, url=url, index_version=version, commit_sha=commit,
                embedding_model=self.embedder.model_name, fingerprint=self.fingerprint(),
                dimension=self.embedder.dimension, chunk_count=len(chunks),
                file_count=file_count, manifest=manifest,
            )
            self.state.activate(record)
        except Exception:
            try:
                self.store.delete_index(repo_id, version)
            except Exception:
                logging.getLogger(__name__).warning("Could not remove a failed staging index.")
            raise
        self._backup(record)
        return record, generated

    def update(self, url: str) -> UpdateResult:
        url = validate_github_url(url)
        repo_id = repository_id(url)
        with self.state.writing(repo_id):
            current = self._active(repo_id)
            with cached_repository(url, self.settings, refresh=True) as repo:
                same = current.commit_sha == repo.commit_sha
                if same and current.manifest is not None:
                    self._backup(current)
                    return UpdateResult(current, None, 0, True)
                old = PreviousChunks.read(self.store, current)
                scan = read_source_files(repo, self.settings, previous=current.manifest)
                chunks = self._split(scan.files)
                chunks.extend(old.copy_files(scan.reused, repo.commit_sha))
                if same:
                    # Upgrade an older record in place only if the old points exactly match.
                    existing = {c for group in old.files.values() for c in group}
                    if len(chunks) != current.chunk_count or set(chunks) != existing:
                        raise ValueError("Stored chunks differ from source. Run index with --reindex.")
                    upgraded = current.model_copy(update={"manifest": scan.manifest})
                    self.state.activate(upgraded)
                    self._backup(upgraded)
                    return UpdateResult(upgraded, None, 0, True)
                changes = (
                    compare_files(current.manifest, scan.manifest)
                    if current.manifest is not None else None
                )
                record, generated = self._publish(
                    url, repo.commit_sha, chunks, scan.manifest, len(scan.manifest), old,
                )
                return UpdateResult(record, changes, generated, False)

    def repair(self, url: str) -> IndexRecord:
        repo_id = repository_id(validate_github_url(url))
        with self.state.writing(repo_id):
            record = self.store.load_backup(repo_id)
            if record is None:
                raise ValueError("No metadata backup exists. Run index or index with --reindex.")
            self._check_config(record)
            try:
                current = self.state.load(repo_id)
            except ValueError:
                current = None
            if current is not None and current != record:
                raise ValueError("The local record and backup disagree. Refusing to overwrite a valid index.")
            self.store.ensure_collection()
            PreviousChunks.read(self.store, record)
            self.state.activate(record)
            return record

    def prune(self, url: str, *, apply: bool = False) -> dict[str, int]:
        repo_id = repository_id(validate_github_url(url))
        with self.state.writing(repo_id):
            current = self._active(repo_id)
            if self.store.load_backup(repo_id) != current:
                raise ValueError("Cleanup requires a matching backup. Run index first.")
            versions = self.store.version_counts(repo_id)
            if versions.pop(current.index_version, None) != current.chunk_count:
                raise ValueError("Active index changed. Cleanup stopped.")
            if apply:
                PreviousChunks.read(self.store, current)
                for version in versions:
                    self.store.delete_index(repo_id, version)
            return versions

    def _validate_question(self, question: str) -> None:
        if not question.strip():
            raise ValueError("Question must be nonempty.")
        char_limit = self.settings.max_question_chars
        if char_limit is not None and len(question) > char_limit:
            raise ValueError(f"Question exceeds the configured limit of {char_limit} characters.")
        limit = min(self.settings.max_question_tokens, self.embedder.token_limit)
        count = self.embedder.count_tokens(question)
        if count > limit:
            raise ValueError(
                f"Question has {count} tokens including special tokens. "
                f"The limit is {limit}. Shorten the question or ask it in parts."
            )

    def search(self, url: str, question: str) -> tuple[IndexRecord, list[SearchHit]]:
        url = validate_github_url(url)
        self._validate_question(question)
        record = self._active(repository_id(url))
        vector = self.embedder.embed_query(question)
        points = self.store.search(
            record.repo_id, record.index_version, vector, self.settings.retrieval_top_k
        )
        hits = []
        for point in points:
            chunk = checked_chunk(record, point.payload or {})
            permalink = (
                f"{record.url}/blob/{record.commit_sha}/{quote(chunk.path, safe='/')}"
                f"#L{chunk.start_line}-L{chunk.end_line}"
            )
            hits.append(SearchHit(
                chunk.path, chunk.start_line, chunk.end_line, chunk.content,
                point.score, permalink, chunk.start_char, chunk.end_char,
            ))
        return record, hits
