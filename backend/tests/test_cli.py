"""Check CLI output and errors without downloading models or contacting services."""

import json
from types import SimpleNamespace

from app import cli
from app.answering import AnswerResponse
from app.config import Settings
from app.generation import GenerationError


def prepare(monkeypatch):
    closed = []
    monkeypatch.setattr(cli, "Settings", lambda: Settings(_env_file=None))

    def model(settings):
        print("Library startup output")
        return SimpleNamespace(dimension=3)

    monkeypatch.setattr(cli, "EmbeddingService", model)
    monkeypatch.setattr(cli, "VectorStore", lambda *args: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(cli, "RepositoryIndex", lambda *args: object())
    monkeypatch.setattr("sys.argv", [
        "repomind", "ask", "https://github.com/owner/repo", "question", "--json",
    ])
    return closed


def test_json_output_contains_only_the_response(monkeypatch, capsys):
    closed = prepare(monkeypatch)
    result = AnswerResponse(
        answer="Insufficient evidence.", citations=[], index_version="v1", insufficient_evidence=True,
    )
    monkeypatch.setattr(cli, "answer_question", lambda *args: result)
    assert cli.main() == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == result.model_dump()
    assert "Library startup output" in output.err
    assert closed == [True]


def test_generation_error_returns_failure_without_a_partial_answer(monkeypatch, capsys):
    closed = prepare(monkeypatch)

    def fail(*args):
        raise GenerationError("Gemini quota was reached.")

    monkeypatch.setattr(cli, "answer_question", fail)
    assert cli.main() == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "Gemini quota" in output.err
    assert closed == [True]


def test_prune_is_a_preview_unless_apply_is_requested(monkeypatch, capsys):
    closed = prepare(monkeypatch)
    calls = []
    app = SimpleNamespace(prune=lambda url, apply: calls.append(apply) or {"v1": 5})
    monkeypatch.setattr(cli, "RepositoryIndex", lambda *args: app)
    for flags in ([], ["--apply"]):
        monkeypatch.setattr("sys.argv", ["repomind", "prune", "https://github.com/owner/repo", *flags])
        assert cli.main() == 0
        output = capsys.readouterr().out
        assert "v1: 5 inactive chunks" in output
        assert ("Preview only" in output) == (not flags)
    assert calls == [False, True]
    assert closed == [True, True]


def test_update_and_repair_report_version(monkeypatch, capsys):
    closed = prepare(monkeypatch)
    record = SimpleNamespace(commit_sha="a" * 40, index_version="v2", chunk_count=5, file_count=3)
    changes = SimpleNamespace(added=[], modified=["a.py"], deleted=[], renamed=[], unchanged=["b", "c"])
    result = SimpleNamespace(record=record, changes=changes, same_version=False, generated=1)
    app = SimpleNamespace(update=lambda url: result, repair=lambda url: record)
    monkeypatch.setattr(cli, "RepositoryIndex", lambda *args: app)
    for command in ("update", "repair"):
        monkeypatch.setattr("sys.argv", ["repomind", command, "https://github.com/owner/repo"])
        assert cli.main() == 0
        output = capsys.readouterr().out
        assert "Index version: v2" in output
        if command == "update":
            assert "generated: 1; reused: 4" in output
        else:
            assert "restored" in output
    assert closed == [True, True]
