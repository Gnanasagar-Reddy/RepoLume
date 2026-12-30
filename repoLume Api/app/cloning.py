"""Bounded Git operations for temporary and persistent bare repositories."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time
from collections.abc import Generator

from app.config import Settings
from app.repositories import validate_github_url


class CloneError(RuntimeError):
    """A repository could not be downloaded within the configured limits."""


@dataclass(frozen=True)
class ClonedRepository:
    url: str
    git_dir: Path
    commit_sha: str


def _git_environment() -> dict[str, str]:
    # Ignore inherited Git overrides and personal credentials/configuration.
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    environment.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GCM_INTERACTIVE="Never",
    )
    return environment


def _directory_bytes(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        try:
            if not path.is_symlink() and path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # Git can rename or remove temporary pack files while we measure.
            continue
    return total


def _stop_process_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            [str(Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"),
             "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def _run_bounded(command: list[str], directory: Path, settings: Settings) -> str:
    """Read a small text response, such as a commit SHA."""
    return _run_bounded_bytes(command, directory, settings, 4096).decode(
        "utf-8", errors="replace"
    ).strip()


def _run_bounded_bytes(
    command: list[str], directory: Path, settings: Settings, max_output_bytes: int
) -> bytes:
    """Monitor time, disk use, and output size without modifying source bytes."""
    if max_output_bytes < 1:
        raise ValueError("Output limit must be positive.")
    deadline = time.monotonic() + settings.clone_timeout_seconds
    with TemporaryFile(dir=directory) as output:
        try:
            process = subprocess.Popen(
                command,
                cwd=directory,
                env=_git_environment(),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                start_new_session=os.name != "nt",
            )
        except OSError:
            raise CloneError("Could not start Git. Check that Git is installed and on PATH.") from None
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise CloneError("Git operation exceeded the time limit.")
                if os.fstat(output.fileno()).st_size > max_output_bytes:
                    raise CloneError("Git operation exceeded the output limit.")
                if _directory_bytes(directory) > settings.max_repo_bytes:
                    raise CloneError("Repository download exceeded the size limit.")
                time.sleep(0.1)
            if _directory_bytes(directory) > settings.max_repo_bytes:
                raise CloneError("Repository download exceeded the size limit.")
            if process.returncode != 0:
                raise CloneError("Git failed. Check that the repository is public, nonempty, and reachable.")
            output.seek(0)
            result = output.read(max_output_bytes + 1)
            if len(result) > max_output_bytes:
                raise CloneError("Git operation exceeded the output limit.")
            return result
        finally:
            if process.poll() is None:
                _stop_process_tree(process)


def read_git_output(
    repository: ClonedRepository,
    arguments: list[str],
    settings: Settings,
    max_output_bytes: int,
) -> bytes:
    """Read a tree or raw blob from a clone; this helper cannot clone or fetch."""
    if not arguments or arguments[0] not in {"ls-tree", "cat-file"}:
        raise ValueError("Only tree and blob reading commands are allowed.")
    command = [
        "git", "--no-pager",
        "-c", "protocol.allow=never",
        "--git-dir", str(repository.git_dir),
        *arguments,
    ]
    return _run_bounded_bytes(
        command, repository.git_dir.parent, settings, max_output_bytes
    )


def git_command(directory: Path) -> list[str]:
    """Share the same transport restrictions across cloning and fetching."""
    hooks_dir = directory / "empty-hooks"
    hooks_dir.mkdir(exist_ok=True)
    return [
        "git",
        "-c", "protocol.allow=never",
        "-c", "protocol.https.allow=always",
        "-c", "http.followRedirects=false",
        "-c", "credential.helper=",
        "-c", f"core.hooksPath={hooks_dir.as_posix()}",
    ]


def head_commit(git_dir: Path, settings: Settings) -> str:
    commit_sha = _run_bounded(
        ["git", "--git-dir", str(git_dir), "rev-parse", "--verify", "HEAD^{commit}"],
        git_dir.parent, settings,
    )
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit_sha):
        raise CloneError("Git returned an invalid commit identifier.")
    return commit_sha


@contextmanager
def clone_repository(url: str, settings: Settings) -> Generator[ClonedRepository, None, None]:
    """Yield a temporary bare clone, then clean it up even if processing fails."""
    canonical_url = validate_github_url(url)
    with TemporaryDirectory(prefix="repolume-") as temporary:
        directory = Path(temporary)
        git_dir = directory / "repository.git"
        _run_bounded(
            git_command(directory) + ["clone", "--bare", "--depth", "1", "--single-branch",
                      "--no-tags", "--no-recurse-submodules", "--template=", "--quiet",
                      "--", canonical_url, str(git_dir)],
            directory,
            settings,
        )
        yield ClonedRepository(canonical_url, git_dir, head_commit(git_dir, settings))
