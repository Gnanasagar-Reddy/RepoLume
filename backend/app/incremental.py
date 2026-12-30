"""Validate stored chunks and reuse embeddings within one compatible index."""

from array import array
from collections import defaultdict
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import isfinite
from pathlib import PurePosixPath

from app.chunking import CodeChunk
from app.index_state import IndexRecord
from app.manifest import FileChanges
from app.source_files import LANGUAGES, path_skip_reason
from app.vector_store import VectorStore


@dataclass(frozen=True)
class UpdateResult:
    record: IndexRecord
    changes: FileChanges | None
    generated: int
    same_version: bool


def checked_chunk(record: IndexRecord, payload: dict) -> CodeChunk:
    if (
        payload.get("repo_id") != record.repo_id
        or payload.get("index_version") != record.index_version
        or payload.get("commit_sha") != record.commit_sha
        or payload.get("embedding_model") != record.embedding_model
    ):
        raise ValueError("Retrieved evidence does not match the active repository index.")
    path, content = payload.get("relative_path"), payload.get("content")
    first, last = payload.get("start_line"), payload.get("end_line")
    start, end = payload.get("start_char"), payload.get("end_char")
    if not (
        isinstance(path, str) and isinstance(content, str) and content.strip()
        and all(type(v) is int for v in (first, last, start, end))
        and 1 <= first <= last and 0 <= start < end
        and end - start == len(content) and path_skip_reason(path) is None
        and payload.get("language") == LANGUAGES[PurePosixPath(path).suffix.lower()]
        and payload.get("chunk_hash") == sha256(content.encode()).hexdigest()
        and (record.manifest is None or path in record.manifest)
    ):
        raise ValueError("Retrieved source metadata is invalid. Run index with --reindex.")
    return CodeChunk(path, payload["language"], record.commit_sha, first, last, start, end,
                     content, payload["chunk_hash"])


@dataclass
class PreviousChunks:
    files: dict[str, list[CodeChunk]] = field(default_factory=lambda: defaultdict(list))
    vectors: dict[str, array] = field(default_factory=dict)

    @classmethod
    def read(cls, store: VectorStore, record: IndexRecord) -> "PreviousChunks":
        previous = cls()
        count = 0
        for point in store.index_points(record.repo_id, record.index_version):
            chunk = checked_chunk(record, point.payload or {})
            vector = point.vector
            if (
                not isinstance(vector, list) or len(vector) != record.dimension
                or not all(isfinite(v) for v in vector) or not any(vector)
            ):
                raise ValueError("Invalid stored embedding. Run index with --reindex.")
            previous.files[chunk.path].append(chunk)
            # A packed array avoids retaining a Python float object per dimension.
            previous.vectors[chunk.chunk_hash] = array("f", vector)
            count += 1
        if count != record.chunk_count or len(previous.files) != record.file_count:
            raise ValueError("Stored index is incomplete. Run index with --reindex.")
        return previous

    def copy_files(self, reused: dict[str, str], commit: str):
        for path, old_path in reused.items():
            for chunk in self.files[old_path]:
                yield replace(chunk, path=path, commit_sha=commit)

    def batch(self, chunks: list[CodeChunk], embedder) -> tuple[list[list[float]], int]:
        missing = {c.chunk_hash: c.content for c in chunks if c.chunk_hash not in self.vectors}
        if missing:
            vectors = embedder.embed_texts(list(missing.values()))
            for digest, vector in zip(missing, vectors, strict=True):
                self.vectors[digest] = array("f", vector)
        return [self.vectors[c.chunk_hash].tolist() for c in chunks], len(missing)
