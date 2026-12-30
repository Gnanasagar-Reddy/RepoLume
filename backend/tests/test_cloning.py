"""Exercise cleanup and failure paths without accessing GitHub."""

from pathlib import Path
import sys

import pytest

from app import cloning
from app.cloning import CloneError, _run_bounded, _run_bounded_bytes, clone_repository
from app.config import Settings


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_clone_records_commit_and_cleans_up(monkeypatch) -> None:
    calls = []

    def fake_run(command, directory, config):
        calls.append(command)
        if "clone" in command:
            Path(command[-1]).mkdir()
            return ""
        return "a" * 40

    monkeypatch.setattr(cloning, "_run_bounded", fake_run)
    with clone_repository("https://github.com/owner/repo.git", settings()) as repository:
        assert repository.commit_sha == "a" * 40
        assert repository.url == "https://github.com/owner/repo"
        assert repository.git_dir.exists()
        location = repository.git_dir.parent
    assert not location.exists()
    assert "--bare" in calls[0]
    assert "--no-recurse-submodules" in calls[0]
    assert "http.followRedirects=false" in calls[0]


def test_cleanup_on_processing_failure(monkeypatch) -> None:
    monkeypatch.setattr(cloning, "_run_bounded", lambda *args: "a" * 40)
    with pytest.raises(RuntimeError, match="processing failed"):
        with clone_repository("https://github.com/owner/repo", settings()) as repository:
            location = repository.git_dir.parent
            raise RuntimeError("processing failed")
    assert not location.exists()


def test_cleanup_on_git_failure(monkeypatch) -> None:
    locations = []

    def fail(command, directory, config):
        locations.append(directory)
        raise CloneError("Git failed")

    monkeypatch.setattr(cloning, "_run_bounded", fail)
    with pytest.raises(CloneError):
        with clone_repository("https://github.com/owner/repo", settings()):
            pytest.fail("Failed clone must not be yielded")
    assert not locations[0].exists()


def test_rejects_invalid_url_before_starting_git(monkeypatch) -> None:
    def fail(*args):
        pytest.fail("Git must not run for an invalid URL")

    monkeypatch.setattr(cloning, "_run_bounded", fail)
    with pytest.raises(ValueError):
        with clone_repository("file:///local/repo", settings()):
            pass


def test_rejects_invalid_commit(monkeypatch) -> None:
    monkeypatch.setattr(cloning, "_run_bounded", lambda *args: "not-a-commit")
    with pytest.raises(CloneError, match="commit identifier"):
        with clone_repository("https://github.com/owner/repo", settings()):
            pass


def test_git_environment_excludes_inherited_credentials(monkeypatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_ASKPASS", "unwanted-program")
    environment = cloning._git_environment()
    assert "GIT_CONFIG_COUNT" not in environment
    assert "GIT_ASKPASS" not in environment
    assert environment["GIT_TERMINAL_PROMPT"] == "0"


def test_command_failure_is_sanitized(tmp_path) -> None:
    with pytest.raises(CloneError, match="Git failed") as error:
        _run_bounded([sys.executable, "-c", "raise SystemExit('sensitive details')"], tmp_path, settings())
    assert "sensitive details" not in str(error.value)


def test_download_timeout(tmp_path) -> None:
    with pytest.raises(CloneError, match="time limit"):
        _run_bounded([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path,
                     settings(clone_timeout_seconds=1))


def test_download_size_limit(tmp_path) -> None:
    script = "from pathlib import Path; Path('large').write_bytes(b'x' * 1024)"
    with pytest.raises(CloneError, match="size limit"):
        _run_bounded([sys.executable, "-c", script], tmp_path, settings(max_repo_bytes=100))


def test_byte_reader_preserves_line_endings_and_whitespace(tmp_path) -> None:
    script = "import sys; sys.stdout.buffer.write(b'  first\\r\\nsecond\\n\\x00')"
    result = _run_bounded_bytes([sys.executable, "-c", script], tmp_path, settings(), 1024)
    assert result == b"  first\r\nsecond\n\x00"


def test_output_limit_rejects_instead_of_truncating(tmp_path) -> None:
    script = "import sys; sys.stdout.buffer.write(b'x' * 1024)"
    with pytest.raises(CloneError, match="output limit"):
        _run_bounded_bytes([sys.executable, "-c", script], tmp_path, settings(), 100)
