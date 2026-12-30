"""Validate citation provenance and abstention without external API calls."""

from types import SimpleNamespace

import pytest

from app.answering import ABSTENTION, answer_question, validate_draft
from app.config import Settings
from app.context import ContextSource
from app.generation import GenerationError, GroundedClaim, GroundedDraft
from app.index_state import IndexRecord, repository_id
from app.indexing import RepositoryIndex, SearchHit


URL = "https://github.com/owner/repo"


def record():
    return IndexRecord(
        repo_id=repository_id(URL), url=URL, index_version="version-1", commit_sha="a" * 40,
        embedding_model="test", fingerprint="test", dimension=3, chunk_count=1, file_count=1,
    )


def sources():
    return [ContextSource("S1", "src/a file.py", 10, 10, 0, 9, "return 1\n")]


def draft(text="The function returns 1.", ids=None, insufficient=False):
    return GroundedDraft(insufficient_evidence=insufficient, claims=[
        GroundedClaim(text=text, source_ids=["S1"] if ids is None else ids)
    ])


def test_answer_citations_are_constructed_from_evidence():
    result = validate_draft(draft(ids=["S1", "S1"]), sources(), record())
    assert result.answer == "The function returns 1. [S1]"
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.path == "src/a file.py"
    assert citation.commit_sha == "a" * 40
    assert citation.url.endswith("/src/a%20file.py#L10-L10")
    assert not result.insufficient_evidence


def test_invented_citation_ids_are_rejected():
    with pytest.raises(GenerationError, match="outside"):
        validate_draft(draft(ids=["S999"]), sources(), record())


@pytest.mark.parametrize("text", [
    "Invented [S999] reference", "See https://example.com",
    "See [fake](src/nonexistent.py)", "Control character \x1b",
])
def test_model_cannot_add_its_own_links_or_citation_markers(text):
    with pytest.raises(GenerationError, match="invalid text"):
        validate_draft(draft(text=text), sources(), record())


def test_abstention_does_not_display_model_claims():
    result = validate_draft(draft(text="This must not be shown.", insufficient=True), sources(), record())
    assert result.answer == ABSTENTION
    assert result.insufficient_evidence
    assert result.citations == []


def test_missing_claims_cannot_be_reported_as_an_answer():
    with pytest.raises(GenerationError, match="no supported claims"):
        validate_draft(GroundedDraft(insufficient_evidence=False, claims=[]), sources(), record())


def test_no_context_abstains_without_calling_gemini():
    application = SimpleNamespace(settings=Settings(_env_file=None), search=lambda *args: (record(), []))

    class MustNotRun:
        def generate(self, *args):
            pytest.fail("Gemini must not be called without selected evidence")

    result = answer_question(application, URL, "unanswerable question", MustNotRun())
    assert result.insufficient_evidence
    assert not result.citations


def test_explicit_legacy_character_limit_is_checked_before_tokenizing():
    application = RepositoryIndex(Settings(_env_file=None, max_question_chars=5), None, None)
    with pytest.raises(ValueError, match="5 characters"):
        answer_question(application, URL, "too long")


def test_retrieval_generation_and_citations_are_connected():
    retrieved = SearchHit("main.py", 1, 1, "return 1\n", 0.9, "ignored", 0, 9)
    application = SimpleNamespace(settings=Settings(_env_file=None), search=lambda *args: (record(), [retrieved]))

    class Generator:
        def generate(self, question, index, evidence):
            assert question == "What is returned?"
            assert evidence[0].content == "return 1\n"
            return draft()

    result = answer_question(application, URL, "What is returned?", Generator())
    assert result.index_version == "version-1"
    assert result.citations[0].path == "main.py"
