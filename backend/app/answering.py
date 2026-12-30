"""Build cited answers from retrieved evidence and validated Gemini claims."""

import re
from urllib.parse import quote

from pydantic import BaseModel

from app.context import assemble_context
from app.generation import GenerationError, GeminiGenerator, GroundedDraft
from app.indexing import RepositoryIndex


ABSTENTION = (
    "The retrieved source does not provide enough evidence to answer this question. "
    "Try naming a specific file, function, or behavior."
)


class Citation(BaseModel):
    id: str
    path: str
    start_line: int
    end_line: int
    commit_sha: str
    url: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    index_version: str
    insufficient_evidence: bool


def validate_draft(draft: GroundedDraft, sources, record) -> AnswerResponse:
    if draft.insufficient_evidence:
        return AnswerResponse(
            answer=ABSTENTION, citations=[], index_version=record.index_version,
            insufficient_evidence=True,
        )
    if not draft.claims:
        raise GenerationError("Gemini supplied no supported claims; no answer was returned.")
    by_id = {source.id: source for source in sources}
    used = []
    paragraphs = []
    for claim in draft.claims:
        text = claim.text.strip()
        if (
            not text or any(ord(char) < 32 and char not in "\n\t" for char in text)
            or re.search(r"\[S[^\]]*\]|https?://|www\.|\]\(", text, flags=re.IGNORECASE)
        ):
            raise GenerationError("Gemini inserted invalid text or its own links; no answer was returned.")
        references = list(dict.fromkeys(claim.source_ids))
        if any(source_id not in by_id for source_id in references):
            raise GenerationError("Gemini cited a source outside the retrieved evidence; no answer was returned.")
        paragraphs.append(f"{text} " + " ".join(f"[{source_id}]" for source_id in references))
        used.extend(source_id for source_id in references if source_id not in used)

    citations = []
    for source_id in used:
        source = by_id[source_id]
        permalink = (
            f"{record.url}/blob/{record.commit_sha}/{quote(source.path, safe='/')}"
            f"#L{source.start_line}-L{source.end_line}"
        )
        citations.append(Citation(
            id=source_id, path=source.path, start_line=source.start_line,
            end_line=source.end_line, commit_sha=record.commit_sha, url=permalink,
        ))
    return AnswerResponse(
        answer="\n\n".join(paragraphs), citations=citations,
        index_version=record.index_version, insufficient_evidence=False,
    )


def answer_question(
    application: RepositoryIndex, url: str, question: str, generator=None
) -> AnswerResponse:
    record, hits = application.search(url, question)
    sources = assemble_context(hits, application.settings)
    if not sources:
        return validate_draft(GroundedDraft(insufficient_evidence=True, claims=[]), [], record)
    generator = generator if generator is not None else GeminiGenerator(application.settings)
    draft = generator.generate(question, record, sources)
    return validate_draft(draft, sources, record)
