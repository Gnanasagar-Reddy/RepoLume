"""Small atomic CLI index records; PostgreSQL replaces these in Milestone 2."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

from filelock import FileLock, Timeout
from pydantic import BaseModel, Field

from app.manifest import Manifest
from app.repositories import validate_github_url
from app.source_files import LANGUAGES, path_skip_reason


def repository_id(url: str) -> str:
    return sha256(url.lower().encode("utf-8")).hexdigest()


class IndexRecord(BaseModel):
    repo_id: str
    url: str
    index_version: str
    commit_sha: str
    embedding_model: str
    fingerprint: str
    dimension: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    file_count: int = Field(ge=1)
    manifest: Manifest | None = None  # Records created before incremental updates.

    def validate_identity(self) -> None:
        canonical = validate_github_url(self.url)
        if canonical != self.url or repository_id(canonical) != self.repo_id:
            raise ValueError("Index record has an inconsistent repository URL or ID.")
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", self.commit_sha) or not self.index_version:
            raise ValueError("Invalid commit or version in index record.")
        if self.manifest is not None:
            if len(self.manifest) != self.file_count:
                raise ValueError("File count does not match the manifest.")
            for path, entry in self.manifest.items():
                if path_skip_reason(path) or LANGUAGES.get(PurePosixPath(path).suffix.lower()) != entry.language:
                    raise ValueError("Invalid source file in manifest.")

    def checksum(self) -> str:
        """Detect accidental edits, including a changed blob ID in otherwise valid JSON."""
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode()).hexdigest()


class IndexState:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, repo_id: str) -> Path:
        if len(repo_id) != 64 or any(char not in "0123456789abcdef" for char in repo_id):
            raise ValueError("Invalid repository identifier.")
        return self.directory / f"{repo_id}.json"

    @contextmanager
    def writing(self, repo_id: str):
        """Serialize publication, repair and pruning across local CLI processes."""
        path = self._path(repo_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        lock = FileLock(path.with_suffix(".lock"))
        try:
            lock.acquire(timeout=0)
        except Timeout:
            raise ValueError("Another index operation is in progress for this repository.") from None
        try:
            yield
        finally:
            lock.release()

    def load(self, repo_id: str) -> IndexRecord | None:
        path = self._path(repo_id)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            payload = json.loads(data)
            record = IndexRecord.model_validate(payload)
            record.validate_identity()
            if record.manifest is not None or "checksum" in payload:
                if payload.get("checksum") != record.checksum():
                    raise ValueError("Stored index checksum mismatch.")
        except ValueError:
            raise ValueError(
                "Stored index record is invalid. Try repair first, or index with --reindex."
            ) from None
        if record.repo_id != repo_id:
            raise ValueError("Stored index record belongs to another repository. Run index with --reindex.")
        return record

    def activate(self, record: IndexRecord) -> None:
        record.validate_identity()
        path = self._path(record.repo_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({**record.model_dump(), "checksum": record.checksum()}, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
