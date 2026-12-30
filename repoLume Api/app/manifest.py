"""File identities for the accepted sources of one indexed commit."""

from collections import defaultdict, deque
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


class FileEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    blob_id: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    size: int = Field(ge=0)
    language: str


Manifest = dict[str, FileEntry]


@dataclass(frozen=True)
class FileChanges:
    added: list[str]
    modified: list[str]
    deleted: list[str]
    renamed: list[tuple[str, str]]
    unchanged: list[str]


def compare_files(before: Manifest, after: Manifest) -> FileChanges:
    """Pair identical removed/added blobs once, in deterministic path order."""
    removed = defaultdict(deque)
    for path in sorted(before.keys() - after.keys()):
        removed[before[path].blob_id].append(path)
    added, renamed = [], []
    for path in sorted(after.keys() - before.keys()):
        matches = removed[after[path].blob_id]
        if matches:
            renamed.append((matches.popleft(), path))
        else:
            added.append(path)
    common = sorted(before.keys() & after.keys())
    return FileChanges(
        added=added, renamed=renamed,
        deleted=sorted(path for paths in removed.values() for path in paths),
        modified=[p for p in common if before[p] != after[p]],
        unchanged=[p for p in common if before[p] == after[p]],
    )
