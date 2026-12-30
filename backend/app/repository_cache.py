"""Keep one verified, shallow Git snapshot per public repository."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout

from app.cloning import CloneError, ClonedRepository, _run_bounded, git_command, head_commit
from app.config import Settings
from app.index_state import repository_id
from app.repositories import validate_github_url


def _open_snapshot(directory: Path, url: str, settings: Settings) -> ClonedRepository:
    git_dir = directory / "repository.git"
    # Only use directories created for this repository. Never fetch from a saved URL.
    marker = directory / "repository.url"
    if (
        directory.is_symlink() or directory.is_junction()
        or git_dir.is_symlink() or git_dir.is_junction()
        or not marker.is_file() or not git_dir.is_dir()
        or marker.read_bytes().lower() != url.lower().encode("ascii")
    ):
        raise CloneError("Unexpected repository cache contents. Check REPOSITORY_CACHE_DIR.")
    return ClonedRepository(url, git_dir, head_commit(git_dir, settings))


def _fetch_snapshot(
    directory: Path, url: str, settings: Settings, previous: ClonedRepository | None,
) -> str:
    """Fetch the default branch into a new bare repository, reusing local objects."""
    git_dir = directory / "repository.git"
    prefix = git_command(directory)
    _run_bounded(
        prefix + ["init", "--bare", "--template=", "--initial-branch=repomind", "--quiet", str(git_dir)],
        directory, settings,
    )
    git = prefix + ["--git-dir", str(git_dir)]
    alternates = git_dir / "objects" / "info" / "alternates"
    if previous is not None:
        # Git can negotiate with the old tip and read unchanged objects without
        # writing to the live cache. The temporary reference must not survive publication.
        objects = (previous.git_dir / "objects").as_posix()
        alternates.write_text(objects + "\n", encoding="utf-8", newline="\n")
        (git_dir / "shallow").write_text(previous.commit_sha + "\n", encoding="ascii", newline="\n")
        _run_bounded(git + ["update-ref", "HEAD", previous.commit_sha], directory, settings)
    _run_bounded(
        git + ["fetch", "--depth=1", "--no-tags", "--no-recurse-submodules",
               "--no-auto-maintenance", "--quiet", "--", url, "+HEAD:refs/heads/repomind"],
        directory, settings,
    )
    commit = head_commit(git_dir, settings)
    if previous is not None:
        if commit == previous.commit_sha:
            return commit  # The caller discards the unchanged staging directory.
        _run_bounded(git + ["repack", "-a", "-d", "-q"], directory, settings)
        alternates.unlink()
    _run_bounded(git + ["fsck", "--connectivity-only", "--no-dangling"], directory, settings)
    (directory / "repository.url").write_bytes(url.encode("ascii"))
    return commit


def _refresh(
    directory: Path, url: str, settings: Settings, previous: ClonedRepository | None,
) -> ClonedRepository:
    with TemporaryDirectory(dir=directory.parent, prefix=".fetch-") as work:
        staging = Path(work) / "new"
        staging.mkdir()
        commit = _fetch_snapshot(staging, url, settings, previous)
        if previous is not None and previous.commit_sha == commit:
            return previous

        # The previous snapshot stays usable until the new one is self-contained.
        backup = directory.with_suffix(".previous")
        if previous is not None:
            directory.rename(backup)
        try:
            staging.rename(directory)
        except OSError:
            if previous is not None:
                backup.rename(directory)
            raise
        if previous is not None:
            backup.rename(Path(work) / "old")
        return ClonedRepository(url, directory / "repository.git", commit)


@contextmanager
def cached_repository(
    url: str, settings: Settings, *, refresh: bool = False, preferred_commit: str | None = None,
) -> Generator[ClonedRepository, None, None]:
    """Reuse a matching snapshot or fetch HEAD, holding a lock throughout use."""
    url = validate_github_url(url)
    root = settings.repository_cache_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / repository_id(url)
    lock = FileLock(directory.with_suffix(".lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise CloneError("This repository cache is in use. Retry after the other operation finishes.") from None
    try:
        backup = directory.with_suffix(".previous")
        if backup.exists() and not directory.exists():
            # An interrupted swap left the previous snapshot as the only copy.
            _open_snapshot(backup, url, settings)
            backup.rename(directory)
        current = _open_snapshot(directory, url, settings) if directory.exists() else None
        if current is not None and backup.exists():
            # Both snapshots survived a completed swap. Validate before retiring the old one.
            _open_snapshot(backup, url, settings)
            with TemporaryDirectory(dir=root, prefix=".retire-") as work:
                backup.rename(Path(work) / "old")
        if current is None or refresh or (preferred_commit and current.commit_sha != preferred_commit):
            current = _refresh(directory, url, settings, current)
        yield current
    finally:
        lock.release()
