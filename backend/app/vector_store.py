"""Store source chunks and retrieve them with mandatory repository/version filters."""

from hashlib import sha256
from math import isfinite
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.chunking import CodeChunk
from app.config import Settings
from app.index_state import IndexRecord


class VectorStore:
    def __init__(self, settings: Settings, dimension: int, client=None) -> None:
        self.collection = settings.qdrant_collection
        self.metadata_collection = f"{self.collection}_metadata"
        self.dimension = dimension
        self.client = client if client is not None else QdrantClient(
            url=str(settings.qdrant_url), timeout=settings.qdrant_timeout_seconds
        )

    def close(self) -> None:
        self.client.close()

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=self.dimension, distance=models.Distance.COSINE),
            )
        parameters = self.client.get_collection(self.collection).config.params.vectors
        if not isinstance(parameters, models.VectorParams) or (
            parameters.size != self.dimension or parameters.distance != models.Distance.COSINE
        ):
            raise ValueError("Qdrant collection has an incompatible vector configuration. Use a new collection name.")

    @staticmethod
    def index_filter(repo_id: str, index_version: str) -> models.Filter:
        if not repo_id or not index_version:
            raise ValueError("Repository and index version are required.")
        return models.Filter(must=[
            models.FieldCondition(key="repo_id", match=models.MatchValue(value=repo_id)),
            models.FieldCondition(key="index_version", match=models.MatchValue(value=index_version)),
        ])

    def _validate_vector(self, vector: list[float]) -> None:
        if len(vector) != self.dimension or not all(isfinite(value) for value in vector):
            raise ValueError("Vector does not match the collection dimension or contains invalid numbers.")

    def upsert_chunks(
        self, repo_id: str, index_version: str, chunks: list[CodeChunk],
        vectors: list[list[float]], embedding_model: str,
    ) -> None:
        self.index_filter(repo_id, index_version)
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have exactly one vector.")
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._validate_vector(vector)
            identity = f"{repo_id}:{index_version}:{chunk.path}:{chunk.start_char}:{chunk.chunk_hash}"
            points.append(models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, identity)), vector=vector,
                payload={
                    "repo_id": repo_id, "index_version": index_version,
                    "commit_sha": chunk.commit_sha, "relative_path": chunk.path,
                    "language": chunk.language, "start_line": chunk.start_line,
                    "end_line": chunk.end_line, "start_char": chunk.start_char,
                    "end_char": chunk.end_char, "chunk_hash": chunk.chunk_hash,
                    "content": chunk.content, "embedding_model": embedding_model,
                },
            ))
        if points:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def count_index(self, repo_id: str, index_version: str) -> int:
        return self.client.count(
            collection_name=self.collection,
            count_filter=self.index_filter(repo_id, index_version), exact=True,
        ).count

    def _scroll(self, scope: models.Filter, *, payload, vectors: bool):
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection, scroll_filter=scope,
                limit=128, offset=offset, with_payload=payload, with_vectors=vectors,
            )
            yield from points
            if offset is None:
                return

    def index_points(self, repo_id: str, version: str):
        return self._scroll(self.index_filter(repo_id, version), payload=True, vectors=True)

    def version_counts(self, repo_id: str) -> dict[str, int]:
        scope = models.Filter(must=[
            models.FieldCondition(key="repo_id", match=models.MatchValue(value=repo_id)),
        ])
        counts = {}
        for point in self._scroll(scope, payload=["index_version"], vectors=False):
            version = (point.payload or {}).get("index_version")
            if not isinstance(version, str) or not version:
                raise ValueError("Invalid version metadata. Cleanup stopped.")
            counts[version] = counts.get(version, 0) + 1
        return counts

    def backup(self, record: IndexRecord) -> None:
        """Keep one committed record per repository outside the searchable collection."""
        record.validate_identity()
        if not self.client.collection_exists(self.metadata_collection):
            self.client.create_collection(collection_name=self.metadata_collection, vectors_config={})
        data = record.model_dump_json()
        self.client.upsert(
            collection_name=self.metadata_collection, wait=True,
            points=[models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, record.repo_id)), vector={},
                payload={"record": data, "checksum": sha256(data.encode()).hexdigest()},
            )],
        )

    def load_backup(self, repo_id: str) -> IndexRecord | None:
        if not self.client.collection_exists(self.metadata_collection):
            return None
        points = self.client.retrieve(
            collection_name=self.metadata_collection, ids=[str(uuid5(NAMESPACE_URL, repo_id))],
            with_payload=True, with_vectors=False,
        )
        if not points:
            return None
        payload = points[0].payload or {}
        data = payload.get("record")
        if not isinstance(data, str) or sha256(data.encode()).hexdigest() != payload.get("checksum"):
            raise ValueError("The Qdrant metadata backup is damaged.")
        record = IndexRecord.model_validate_json(data)
        record.validate_identity()
        if record.repo_id != repo_id:
            raise ValueError("The Qdrant backup belongs to a different repository.")
        return record

    def delete_index(self, repo_id: str, index_version: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(filter=self.index_filter(repo_id, index_version)),
            wait=True,
        )

    def search(self, repo_id: str, index_version: str, vector: list[float], limit: int):
        self._validate_vector(vector)
        if not 1 <= limit <= 50:
            raise ValueError("Search limit must be between 1 and 50.")
        return self.client.query_points(
            collection_name=self.collection, query=vector,
            query_filter=self.index_filter(repo_id, index_version),
            limit=limit, with_payload=True, with_vectors=False,
        ).points
