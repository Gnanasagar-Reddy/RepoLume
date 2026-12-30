"""Assemble bounded evidence and remove overlapping text using source offsets."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
import json
from math import isfinite
import re

from app.config import Settings
from app.indexing import SearchHit


@dataclass(frozen=True)
class ContextSource:
    id: str
    path: str
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    content: str


def evidence_json(sources: list[ContextSource]) -> str:
    return json.dumps([asdict(source) for source in sources], ensure_ascii=False)


def _uncovered_ranges(hit: SearchHit, accepted: list[ContextSource]):
    ranges = [(hit.start_char, hit.end_char)]
    for previous in accepted:
        if previous.path != hit.path:
            continue
        first = max(hit.start_char, previous.start_char)
        last = min(hit.end_char, previous.end_char)
        if first >= last:
            continue
        original = hit.content[first - hit.start_char:last - hit.start_char]
        existing = previous.content[first - previous.start_char:last - previous.start_char]
        if original != existing:
            raise ValueError("Retrieved source chunks disagree in an overlapping range.")
        remaining = []
        for start, end in ranges:
            if previous.end_char <= start or previous.start_char >= end:
                remaining.append((start, end))
            else:
                if start < previous.start_char:
                    remaining.append((start, previous.start_char))
                if previous.end_char < end:
                    remaining.append((previous.end_char, end))
        ranges = remaining
    return ranges


def assemble_context(hits: list[SearchHit], settings: Settings) -> list[ContextSource]:
    """Keep higher-scoring evidence first, without truncating source text."""
    accepted: list[ContextSource] = []
    for hit in sorted(hits, key=lambda candidate: candidate.score, reverse=True):
        if not isfinite(hit.score) or hit.score < settings.retrieval_min_score:
            continue
        if hit.start_char < 0 or hit.end_char - hit.start_char != len(hit.content):
            raise ValueError("Retrieved source offsets are invalid.")
        line_starts = [0] + [match.end() for match in re.finditer(r"\r\n|\r|\n", hit.content)]
        for start, end in _uncovered_ranges(hit, accepted):
            relative_start, relative_end = start - hit.start_char, end - hit.start_char
            content = hit.content[relative_start:relative_end]
            if not content.strip():
                continue
            source = ContextSource(
                id=f"S{len(accepted) + 1}", path=hit.path,
                start_line=hit.start_line + bisect_right(line_starts, relative_start) - 1,
                end_line=hit.start_line + bisect_right(line_starts, relative_end - 1) - 1,
                start_char=start, end_char=end, content=content,
            )
            if len(evidence_json([*accepted, source])) > settings.max_context_chars:
                continue
            accepted.append(source)
            if len(accepted) >= settings.max_context_sources:
                return accepted
    return accepted
